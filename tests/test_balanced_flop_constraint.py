"""Independent checks of the constrained game's native CFR equations."""
import time

import numpy as np
import pytest

from hunl_escher.balanced_flop_validation import (
    verify_branch_support_recovery, verify_hidden_choices_and_zero_floor,
    verify_public_constraint, verify_sampled_constraint, verify_terminal_constraint,
)
from hunl_escher.flop_solver import FlopSolver, verify_backend


@pytest.mark.parametrize('beta', [0., .15, .5, .9])
def test_virtual_actions_and_actual_averages_match_closed_form(beta):
    assert verify_terminal_constraint(beta)


@pytest.mark.parametrize('beta', [.15, .5, .9])
def test_sampled_prefix_weights_and_nested_actual_values_match_independent_reference(beta):
    assert verify_sampled_constraint(beta)


def test_public_floor_recovers_actual_updates_without_manufacturing_support():
    result = verify_branch_support_recovery()
    assert result['unconstrained_initial_updates'] == result['unconstrained_final_updates'] == 6
    assert result['constrained_final_updates'] > 16
    assert result['constrained_final_ess'] > 8


def test_floor_does_not_invent_target_mass_where_blueprint_and_variable_policy_are_zero():
    nodes = [dict(player=0, actions=[0, 1], children=[1, 2]),
             dict(kind='terminal', value=1.),
             dict(player=1, actions=[0, 1], children=[3, 4]),
             dict(kind='terminal', value=0.), dict(kind='terminal', value=0.)]
    prior = {0: np.asarray([[1., 0.]]), 2: np.asarray([[.5, .5]])}
    with FlopSolver(nodes, prior, buckets=1, threads=1, action_exploration=1.,
                    public_blueprint_floor=.5) as solver:
        for _ in range(8):
            solver.prepare(np.zeros((32, 2), dtype=np.int32), np.ones(32))
            solver.commit([])
        assert solver.counts(2)['regret_updates'][0] == 0
        assert solver.support(2)['regret_ess'][0] == 0
        assert solver.counts(2)['average_updates'][0] == 256
        np.testing.assert_array_equal(solver.strategy(0), [[1., 0.]])


def test_hidden_choice_game_unconstrained_and_zero_floor_exact():
    assert verify_hidden_choices_and_zero_floor()
    # Existing independent analytic/reference certificate must still pass for
    # the untouched zero-floor algorithm, not only a self-comparison.
    result = verify_backend()
    assert result['status'] == 'VERIFIED', result


def test_production_constraint_certificate():
    result = verify_public_constraint()
    assert result['status'] == 'VERIFIED', result
    assert len(result['checks']) == 4 and all(result['checks'].values())


@pytest.mark.parametrize('beta', [-.1, 1., float('nan'), float('inf')])
def test_invalid_public_constraint_rejected(beta):
    with pytest.raises(ValueError, match='public_blueprint_floor'):
        FlopSolver([dict(kind='boundary', boundary=0)], {}, buckets=1,
                   public_blueprint_floor=beta)


def test_expired_constrained_commit_preserves_regrets_averages_counts_and_support():
    nodes = [dict(player=0, actions=[0, 1], children=[1, 2]),
             dict(kind='boundary', boundary=0), dict(kind='boundary', boundary=1)]
    with FlopSolver(nodes, {0: np.asarray([[.7, .3]])}, buckets=1,
                    public_blueprint_floor=.5, action_exploration=.5) as solver:
        pairs = np.zeros((16, 2), dtype=np.int32)
        requests = solver.prepare(pairs, np.ones(16))
        solver.commit(np.asarray([a-b+boundary for _, boundary, a, b in requests]))
        def snapshots():
            rows = [solver.snapshot(0), solver.support(0)]
            for boundary in (0, 1):
                for actor in (0, 1):
                    rows += [solver.continuation_snapshot(boundary, actor),
                             solver.continuation_support(boundary, actor)]
            return rows
        before = snapshots()
        requests = solver.prepare(pairs, np.ones(16))
        assert not solver.commit(np.ones(len(requests)), deadline=time.monotonic()-1)
        for old, new in zip(before, snapshots()):
            for key in old:
                np.testing.assert_array_equal(old[key], new[key])
