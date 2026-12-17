"""The sampled flop backend must preserve information and commit whole updates."""
import time

import numpy as np
import pytest

from hunl_escher.flop_solver import FlopSolver, verify_backend, warmup_compiled
from hunl_escher.search_cfr import SearchBudgetExpired


def matrix_nodes():
    return [{'kind': 'boundary', 'boundary': 3}]


def simple_nodes():
    return [{'player': 0, 'actions': [5, 9], 'children': [1, 2]},
            {'kind': 'terminal', 'value': 2.},
            {'kind': 'terminal', 'value': -1.}]


def values(requests):
    # A nonseparable payoff exposes any leak of the opponent's hidden choice.
    return np.asarray([(a == b) * 2. + .1 * a - .3 * b for _, _, a, b in requests])


def test_independent_native_reference_certificate():
    result = verify_backend()
    assert result['status'] == 'VERIFIED', result
    assert all(result['checks'].values())
    assert 'exact private-card conflict exclusion' in result['adapter_checks_required']
    assert len(warmup_compiled()['source_sha256']) == 64


def test_public_decision_expands_all_traverser_actions_and_keeps_action_labels():
    with FlopSolver(simple_nodes(), {0: np.asarray([[.9, .1], [.2, .8]])},
                    buckets=2, threads=12) as solver:
        assert solver.actions[0] == (5, 9)
        request = solver.prepare(np.asarray([[0, 1]]), [2.], seeds=[0])
        assert request.shape == (0, 4)
        assert solver.commit([])
        snapshot = solver.snapshot(0)
        np.testing.assert_allclose(snapshot['regrets'][0], [.6, -5.4])
        np.testing.assert_allclose(snapshot['strategy_sum'][0], [1.8, .2])
        np.testing.assert_array_equal(snapshot['regret_updates'], [1, 0])
        np.testing.assert_array_equal(snapshot['average_updates'], [1, 0])
        np.testing.assert_allclose(solver.strategy(0)[1], [.2, .8])
        assert solver.diagnostics()['completed_minibatches'] == 1
        assert solver.diagnostics()['completed_private_deal_samples'] == 1


def test_early_strategy_preserves_blueprint_without_regret_signal():
    nodes = simple_nodes()
    nodes[1]['value'] = nodes[2]['value'] = 0.
    with FlopSolver(nodes, {0: np.asarray([[.9, .1]])}, buckets=1) as solver:
        for round_id in range(5):
            requests = solver.prepare(np.zeros((7, 2), dtype=np.int32), np.ones(7))
            assert len(requests) == 0
            assert solver.commit([])
            np.testing.assert_allclose(solver.strategy(0), [[.9, .1]])
        snapshot = solver.snapshot(0)
        # Five minibatch weights 1+2+3+4+5; seven frozen samples are averaged.
        np.testing.assert_allclose(snapshot['strategy_sum'], [[13.5, 1.5]])
        np.testing.assert_array_equal(snapshot['regret_updates'], [35])
        assert solver.diagnostics()['completed_minibatches'] == 5


def test_hidden_opponent_choices_share_infoset_and_exact_own_bucket_only():
    with FlopSolver(matrix_nodes(), {}, buckets=4, threads=12) as solver:
        requests = solver.prepare(np.asarray([[1, 3]]), [1.], seeds=[20])
        assert len(requests) == 8
        assert np.array_equal(requests[:4, 2], np.arange(4))
        assert np.array_equal(requests[4:, 3], np.arange(4))
        assert len(set(requests[4:, 2])) == 1
        assert solver.commit(values(requests))
        first = solver.continuation_snapshot(3, 0)
        second = solver.continuation_snapshot(3, 1)
        np.testing.assert_array_equal(first['regret_updates'], [0, 1, 0, 0])
        np.testing.assert_array_equal(second['regret_updates'], [0, 0, 0, 1])
        np.testing.assert_array_equal(second['average_updates'], [0, 0, 0, 4])
        assert solver.diagnostics()['information_tables'] == 2
        assert first['regrets'].shape == (4, 4)
        assert second['regrets'].shape == (4, 4)


def test_native_thread_count_does_not_change_sampled_learning_over_multiple_rounds():
    pairs = np.asarray([[i % 5, (i + 2) % 5] for i in range(32)])
    weights = np.linspace(.1, 2., 32)
    with FlopSolver(matrix_nodes(), {}, buckets=5, threads=1, seed=0) as serial, \
            FlopSolver(matrix_nodes(), {}, buckets=5, threads=12, seed=0) as parallel:
        for _ in range(10):
            first = serial.prepare(pairs, weights)
            second = parallel.prepare(pairs, weights)
            np.testing.assert_array_equal(first, second)
            assert serial.commit(values(first))
            assert parallel.commit(values(second))
            for player in (0, 1):
                a, b = serial.continuation_snapshot(3, player), parallel.continuation_snapshot(3, player)
                for key in a:
                    np.testing.assert_array_equal(a[key], b[key])
        assert parallel.diagnostics()['solver_threads'] == 12
        assert parallel.diagnostics()['native_tasks'] > 0


def test_importance_weight_scales_both_regrets_and_average_not_strategy():
    pairs = np.asarray([[0, 0], [1, 1]])
    with FlopSolver(matrix_nodes(), {}, buckets=2, seed=9) as unit, \
            FlopSolver(matrix_nodes(), {}, buckets=2, seed=9) as weighted:
        a = unit.prepare(pairs, [1., 1.])
        b = weighted.prepare(pairs, [2., 2.])
        np.testing.assert_array_equal(a, b)
        assert unit.commit(values(a)) and weighted.commit(values(b))
        for player in (0, 1):
            first, second = unit.continuation_snapshot(3, player), weighted.continuation_snapshot(3, player)
            np.testing.assert_allclose(second['regrets'], 2 * first['regrets'])
            np.testing.assert_allclose(second['strategy_sum'], 2 * first['strategy_sum'])
            np.testing.assert_allclose(second['strategy'], first['strategy'])


def test_all_in_boundary_has_no_fictitious_continuation_decisions():
    with FlopSolver([{'kind': 'rollout', 'boundary': 8}], {}, buckets=128) as solver:
        requests = solver.prepare(np.asarray([[1, 4], [7, 10]]), [1., 1.])
        np.testing.assert_array_equal(requests[:, 1:], [[8, 0, 0]] * 4)
        assert solver.commit(np.ones(len(requests)))
        assert solver.diagnostics()['information_tables'] == 0


def test_public_history_nodes_never_share_tables():
    nodes = [{'player': 0, 'actions': [0, 1], 'children': [1, 2]},
             {'player': 1, 'actions': [0, 1], 'children': [3, 4]},
             {'player': 1, 'actions': [0, 1], 'children': [5, 6]},
             *[{'kind': 'terminal', 'value': v} for v in (2., 3., -1., 4.)]]
    prior = {0: np.asarray([[.9, .1]]), 1: np.asarray([[1., 0.]]), 2: np.asarray([[1., 0.]])}
    with FlopSolver(nodes, prior, buckets=1) as solver:
        solver.prepare(np.asarray([[0, 0]]), [1.], seeds=[0])
        solver.commit([])
        np.testing.assert_allclose(solver.snapshot(0)['regrets'], [[.3, -2.7]])
        first, second = solver.snapshot(1), solver.snapshot(2)
        assert first['regret_updates'][0] + second['regret_updates'][0] == 1
        if first['regret_updates'][0]:
            np.testing.assert_allclose(first['regrets'], [[0., -1.]])
            np.testing.assert_allclose(second['regrets'], [[0., 0.]])
        else:
            np.testing.assert_allclose(first['regrets'], [[0., 0.]])
            np.testing.assert_allclose(second['regrets'], [[0., -5.]])
        np.testing.assert_allclose(first['strategy_sum'], [[1., 0.]])
        np.testing.assert_allclose(second['strategy_sum'], [[1., 0.]])


def test_expired_preparation_and_commit_leave_all_tables_unchanged():
    with FlopSolver(matrix_nodes(), {}, buckets=2) as solver:
        pairs = np.asarray([[0, 1]])
        requests = solver.prepare(pairs, [1.])
        solver.commit(values(requests))
        before = [solver.continuation_snapshot(3, p) for p in (0, 1)]
        with pytest.raises(SearchBudgetExpired):
            solver.prepare(pairs, [1.], deadline=time.monotonic() - 1)
        requests = solver.prepare(pairs, [1.])
        assert not solver.commit(values(requests), deadline=time.monotonic() - 1)
        for p in (0, 1):
            after = solver.continuation_snapshot(3, p)
            for key in after:
                np.testing.assert_array_equal(after[key], before[p][key])
        assert solver.diagnostics()['completed_minibatches'] == 1
        assert solver.diagnostics()['aborted_minibatches'] >= 1


@pytest.mark.parametrize('bad', [lambda n: [float('nan')] * n,
    lambda n: [float('inf')] * n, lambda n: [1.] * (n - 1)])
def test_bad_rollout_values_discard_entire_pending_batch(bad):
    with FlopSolver(matrix_nodes(), {}, buckets=2) as solver:
        requests = solver.prepare(np.asarray([[0, 1]]), [1.])
        with pytest.raises(ValueError):
            solver.commit(bad(len(requests)))
        assert solver.diagnostics()['completed_minibatches'] == 0
        assert solver.diagnostics()['pending_minibatch'] == 0
        assert not solver.continuation_counts(3, 0)['regret_updates'].any()


def test_preparation_must_be_consumed_and_closed_solver_rejected():
    solver = FlopSolver(matrix_nodes(), {}, buckets=1)
    solver.prepare(np.asarray([[0, 0]]), [1.])
    with pytest.raises(RuntimeError, match='outstanding'):
        solver.prepare(np.asarray([[0, 0]]), [1.])
    solver.discard()
    solver.close()
    solver.close()
    assert solver.diagnostics()['pending_minibatch'] == 0
    with pytest.raises(RuntimeError, match='closed'):
        solver.prepare(np.asarray([[0, 0]]), [1.])


@pytest.mark.parametrize('pairs,weights', [([[1.1, 0]], [1.]), ([[2, 0]], [1.]),
    ([[-1, 0]], [1.]), ([[0, 0]], [0.]), ([[0, 0]], [-1.]),
    ([[0, 0]], [np.inf]), ([[0, 0]], []), ([], [])])
def test_invalid_samples_rejected(pairs, weights):
    with FlopSolver(matrix_nodes(), {}, buckets=2) as solver:
        with pytest.raises(ValueError):
            solver.prepare(np.asarray(pairs), weights)


@pytest.mark.parametrize('nodes,priors', [
    ([{'player': 0, 'actions': [0], 'children': [0]}], {0: np.ones((1, 1))}),
    ([{'player': 0, 'actions': [0, 1], 'children': [1, 1]},
      {'kind': 'terminal', 'value': 0.}], {0: np.ones((1, 2))}),
    ([{'kind': 'boundary', 'boundary': 1}, {'kind': 'boundary', 'boundary': 1}], {}),
    (simple_nodes(), {0: np.asarray([[np.nan, 1.]])}),
    (simple_nodes(), {0: np.asarray([[0., 0.]])}),
    (simple_nodes(), {}),
    ([{'kind': 'terminal', 'value': np.inf}], {}),
])
def test_invalid_tree_or_prior_rejected(nodes, priors):
    with pytest.raises(ValueError):
        FlopSolver(nodes, priors, buckets=1)


def test_memory_admission_fails_before_starting_solver():
    with pytest.raises(MemoryError):
        FlopSolver(simple_nodes(), {0: np.ones((128, 2))}, max_memory_bytes=1)


def test_underflowed_prefix_weights_do_not_manufacture_coverage():
    nodes = [dict(player=1, actions=[0, 1], children=[1, 2]),
             dict(player=1, actions=[0, 1], children=[3, 4]),
             dict(kind='terminal', value=0.), dict(kind='boundary', boundary=0),
             dict(kind='terminal', value=0.)]
    priors = {i: np.asarray([[1e-300, 1.]]) for i in (0, 1)}
    proposals = {i: [.99, .01] for i in (0, 1)}
    with FlopSolver(nodes, priors, buckets=1, action_exploration=1.,
                    public_proposal_priors=proposals) as solver:
        requests = solver.prepare(np.zeros((32, 2), dtype=np.int32), np.ones(32), seeds=range(32))
        assert solver.commit(values(requests))
        assert solver.continuation_counts(0, 0)['regret_updates'][0] == 0
        assert solver.continuation_counts(0, 1)['average_updates'][0] == 0
        assert solver.continuation_counts(0, 1)['regret_updates'][0] == 32


@pytest.mark.parametrize('exploration', [-.1, 1.1, np.nan, np.inf])
def test_invalid_exploration_rejected(exploration):
    with pytest.raises(ValueError, match='action_exploration'):
        FlopSolver(matrix_nodes(), {}, action_exploration=exploration)


@pytest.mark.parametrize('proposal', [{0: [0., 1.]}, {0: [-1., 1.]},
    {0: [np.nan, 1.]}, {0: [1.]}, {1: [1., 1.]}])
def test_invalid_public_exploration_prior_rejected(proposal):
    with pytest.raises(ValueError):
        FlopSolver(simple_nodes(), {0: np.ones((1, 2))}, buckets=1,
                   public_proposal_priors=proposal)


def test_exploration_certificate_covers_production_proposal_and_hidden_choices():
    result = verify_backend()
    assert result['status'] == 'VERIFIED', result
    for key in ('nested_public_exploration_python_reference',
                'exploration_upstream_values_and_prefix_average_weights',
                'nonuniform_public_proposal_thread_identity',
                'learned_hidden_choice_exploration_python_reference',
                'zero_target_actions_do_not_manufacture_coverage'):
        assert result['checks'][key]
