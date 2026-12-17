"""Independent numerical references and bounded offline admission cleanup."""
from copy import deepcopy
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hunl_escher import robust_range_preflight as preflight
from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import HAND_ARRAY
from test_slumbot_search_policy import Blueprint, interior_raise, position


def histories():
    return json.loads(preflight.HISTORIES.read_text())['positions']


@pytest.mark.parametrize('index', range(4))
def test_reference_histories_reconstruct_exact_public_state_without_saved_private_cards(index):
    spec = histories()[index]
    game = load_hunl_game(tuple(spec['action_menu']))
    state, events = preflight.reconstruct_history(game, spec)
    view = state.decision_view()
    assert view.board_cards == tuple(spec['board_cards'])
    assert view.public_history == tuple(spec['public_history'])
    assert view.contributions == tuple(spec['contributions_chips'])
    assert view.stacks == tuple(spec['stacks_chips'])
    assert len(events) == sum(code != 0 for code in spec['public_history'])
    assert not {'hole_cards', 'private_cards', 'hero_hole_cards'} & set(spec)
    dummy = tuple(c for c in range(52) if c not in spec['board_cards'])[:4]
    assert tuple(state._cards[:4]) == dummy
    assert not set(dummy) & set(spec['board_cards'])


@pytest.mark.parametrize('field,value', [('pot_chips', 12345), ('actor', 0),
    ('stacks_chips', [0, 0]), ('contributions_chips', [1, 2])])
def test_recorded_state_mismatch_fails_admission(field, value):
    spec = deepcopy(histories()[0])
    spec[field] = value
    with pytest.raises(AssertionError, match='reconstructed exactly'):
        preflight.reconstruct_history(load_hunl_game(tuple(spec['action_menu'])), spec)


@pytest.mark.parametrize('index', range(4))
def test_fake_blueprint_full_history_checks_independent_posteriors_and_exact_own_commits(index):
    result = preflight.check_recorded_position(Blueprint(), histories()[index])
    assert result['passed']
    assert result['maximum_absolute_error'] < 1e-12
    for key in ('exact_public_history', 'own_commitments_unsmoothed',
                'blockers_exact', 'disabled_correction_identity', 'immutable_past_actions'):
        assert result[key] is True
    diagnostics = result['posterior_diagnostics']
    assert diagnostics['robust_range_opponent_posterior_tv_sum'] > 0
    assert diagnostics['robust_range_own_posterior_tv_sum'] < 1e-12
    assert diagnostics['robust_range_opponent_control_effective_support_sum'] > 0
    assert diagnostics['robust_range_opponent_candidate_effective_support_sum'] > 0
    assert result['blueprint_rows_evaluated'] > len(HAND_ARRAY)
    assert result['wall_seconds'] >= 0


def test_independent_on_menu_and_log_pot_interpolation_reference():
    view = position().decision_view()
    lower, observed, upper = interior_raise(view)
    matrix = np.arange(3 * len(view.legal_mask), dtype=float).reshape(3, -1) / 20
    lo = view.native_actions.index(lower)
    hi = view.native_actions.index(upper)
    x = lambda amount: math.log1p((amount - max(view.contributions)) / view.pot)
    weight = (x(observed) - x(lower)) / (x(upper) - x(lower))
    np.testing.assert_array_equal(preflight._action_column(matrix, view, lower), matrix[:, lo])
    expected = (1 - weight) * matrix[:, lo] + weight * matrix[:, hi]
    np.testing.assert_allclose(preflight._action_column(matrix, view, observed), expected, rtol=0, atol=1e-15)
    with pytest.raises(ValueError, match='Invalid observed'):
        preflight._action_column(matrix, view, 999999)


def test_independent_endpoint_clamp_reference_keeps_exact_public_history():
    state = position(menu=('fold', 'check_call', 'pot', 'all_in'))
    view = state.decision_view()
    native = view.min_raise_to
    assert native not in view.native_actions
    matrix = np.arange(3 * len(view.legal_mask), dtype=float).reshape(3, -1)
    nearest = min(n for n, legal in zip(view.native_actions, view.legal_mask)
                  if legal and n is not None and n >= 2)
    np.testing.assert_array_equal(preflight._action_column(matrix, view, native),
                                  matrix[:, view.native_actions.index(nearest)])
    before = state.decision_view()
    assert before == view


def test_known_model_diagnostics_reproduce_independent_product_posteriors():
    result = preflight.check_known_opponent_models()
    assert result['passed'] and result['observed_synthetic_actions'] == [2, 1, 2]
    prior = np.array([.1, .2, .3, .4])
    base = np.array([[.95, .04, .01], [.15, .8, .05], [.05, .15, .8], [.5, .1, .4]])
    tempered = base ** (2 / 3)
    tempered /= tempered.sum(axis=1, keepdims=True)
    models = {'candidate': .98 * tempered + .02 / 3,
              'control': (1 - 1e-6) * base + 1e-6 / 3}
    truth_models = {'blueprint': base, 'tempered': models['candidate'],
                    'uniform': np.ones_like(base) / 3,
                    'raise_biased': base * np.array([1., 1., 3.])}
    posterior = lambda table: prior * table[:, 2] * table[:, 1] * table[:, 2]
    for name, truth in truth_models.items():
        truth = truth / truth.sum(axis=1, keepdims=True)
        p = posterior(truth)
        p /= p.sum()
        for arm, model in models.items():
            q = posterior(model)
            q /= q.sum()
            expected_kl = np.dot(p, np.log(p / q))
            expected_loss = -np.sum(prior[:, None] * truth * np.log(model))
            assert result['diagnostics'][name][arm]['posterior_kl'] == pytest.approx(expected_kl, abs=1e-14)
            assert result['diagnostics'][name][arm]['expected_action_log_loss'] == pytest.approx(expected_loss)
    # Admission establishes arithmetic, never a rule that smoothing must win.
    diagnostics = result['diagnostics']
    assert diagnostics['blueprint']['control']['posterior_kl'] < diagnostics['blueprint']['candidate']['posterior_kl']
    assert diagnostics['tempered']['candidate']['posterior_kl'] < diagnostics['tempered']['control']['posterior_kl']


def passing_worker(checkpoint, connection):
    connection.send(dict(status='PASS', checks_passed=True,
        no_external_requests=True, worker_pid=os.getpid()))
    connection.close()


def failing_worker(checkpoint, connection):
    connection.send(dict(status='FAIL', checks_passed=False, error='Deliberate offline failure'))
    connection.close()


def malformed_worker(checkpoint, connection):
    connection.send(['not', 'a', 'verdict'])
    connection.close()


def inconsistent_worker(checkpoint, connection):
    connection.send(dict(status='PASS', checks_passed=False))
    connection.close()


def silent_worker(checkpoint, connection):
    connection.close()


def hanging_worker(checkpoint, connection):
    if os.name == 'posix':
        os.setsid()
    time.sleep(60)


def pass_then_hang_worker(checkpoint, connection):
    if os.name == 'posix':
        os.setsid()
    connection.send(dict(status='PASS', checks_passed=True))
    time.sleep(60)


@pytest.mark.parametrize('worker,expected', [(passing_worker, 'PASS'),
    (failing_worker, 'FAIL'), (malformed_worker, 'FAIL'),
    (inconsistent_worker, 'FAIL'), (silent_worker, 'FAIL')])
def test_spawned_offline_verdicts_always_publish_and_restore_environment(tmp_path, monkeypatch, worker, expected):
    monkeypatch.setenv('OMP_NUM_THREADS', '7')
    monkeypatch.delenv('MKL_NUM_THREADS', raising=False)
    before = {key: os.environ.get(key) for key in
              ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')}
    report = preflight.run_preflight('not-read-by-offline-fixture.pkl', tmp_path,
                                     max_seconds=8, _worker_target=worker)
    assert report['status'] == expected and report['checks_passed'] == (expected == 'PASS')
    assert report['workers_stopped'] and report['worker_exitcode'] == 0
    assert report['wall_seconds'] < 8
    assert json.loads((tmp_path / 'engineering_preflight.json').read_text()) == report
    assert not (tmp_path / 'engineering_preflight.json.tmp').exists()
    assert {key: os.environ.get(key) for key in before} == before
    assert not mp.active_children()


@pytest.mark.parametrize('worker', [hanging_worker, pass_then_hang_worker])
def test_hanging_worker_is_stopped_and_a_premature_pass_is_rejected(tmp_path, worker):
    report = preflight.run_preflight('not-read.pkl', tmp_path,
                                     max_seconds=4, _worker_target=worker)
    assert report['status'] == 'FAIL' and report['checks_passed'] is False
    assert report['workers_stopped'] and report['worker_exitcode'] != 0
    assert report['wall_seconds'] < 4
    assert json.loads((tmp_path / 'engineering_preflight.json').read_text()) == report
    assert not mp.active_children()


@pytest.mark.parametrize('budget', [0, -1, float('nan'), float('inf'), 901])
def test_invalid_budgets_do_not_start_worker(tmp_path, budget):
    with pytest.raises(ValueError, match='budget'):
        preflight.run_preflight('absent.pkl', tmp_path, max_seconds=budget, _worker_target=passing_worker)
    assert not (tmp_path / 'engineering_preflight.json').exists()


@pytest.mark.skipif(os.name != 'posix', reason='Private POSIX worker process groups')
def test_stop_signals_descendant_group_after_root_has_exited_and_avoids_getpgid_race(monkeypatch):
    actions = []
    process = SimpleNamespace(pid=12345, join=lambda **kwargs: None,
                              is_alive=lambda: False)
    monkeypatch.setattr(preflight.os, 'getpgid', lambda pid: pytest.fail('Racy getpgid lookup'))
    monkeypatch.setattr(preflight.os, 'killpg', lambda pid, sig: actions.append((pid, sig)))
    assert preflight._stop(process)
    assert actions == [(12345, signal.SIGTERM), (12345, signal.SIGKILL)]


@pytest.mark.skipif(os.name != 'posix', reason='Private POSIX worker process groups')
def test_stop_accepts_process_group_disappearing_during_shutdown(monkeypatch):
    calls = []
    process = SimpleNamespace(pid=12345, join=lambda **kwargs: None, is_alive=lambda: False)
    def disappeared(pid, sig):
        calls.append((pid, sig))
        raise ProcessLookupError()
    monkeypatch.setattr(preflight.os, 'killpg', disappeared)
    assert preflight._stop(process)
    assert len(calls) == 2


@pytest.mark.skipif(os.name != 'posix', reason='Private POSIX worker process groups')
def test_group_signal_failure_still_stops_owned_child_and_fails_closed(monkeypatch):
    alive, terminated = [True], []
    def terminate():
        terminated.append(True)
        alive[0] = False
    process = SimpleNamespace(pid=12345, join=lambda **kwargs: None,
        is_alive=lambda: alive[0], terminate=terminate, kill=terminate)
    def denied(pid, sig):
        raise PermissionError('synthetic process-group signal failure')
    monkeypatch.setattr(preflight.os, 'killpg', denied)
    assert preflight._stop(process) is False
    assert terminated and not alive[0]


def test_cleanup_error_still_restores_environment_and_publishes_failure(tmp_path, monkeypatch):
    original = preflight._stop
    def fail_after_stop(process):
        assert original(process)
        raise PermissionError('synthetic group cleanup error')
    monkeypatch.setattr(preflight, '_stop', fail_after_stop)
    monkeypatch.setenv('OMP_NUM_THREADS', '9')
    report = preflight.run_preflight('not-read.pkl', tmp_path,
                                     max_seconds=8, _worker_target=passing_worker)
    assert report['status'] == 'FAIL' and report['checks_passed'] is False
    assert not report['workers_stopped'] and report['worker_exitcode'] == 0
    assert 'PermissionError' in report['worker_cleanup_error']
    assert os.environ['OMP_NUM_THREADS'] == '9'
    assert json.loads((tmp_path / 'engineering_preflight.json').read_text()) == report
