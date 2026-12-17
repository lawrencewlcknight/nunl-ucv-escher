"""Bounded, offline admission checks for the frozen opponent-range experiment.

These checks establish numerical/implementation consistency, not superiority of
the likelihood model. No Slumbot requests or fitted parameters are involved.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import time

from .robust_range_config import PREFLIGHT_MAX_SECONDS, verify_sources

CHECKPOINT_SHA256 = '7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98'
HISTORIES = Path(__file__).with_name('robust_range_reference_histories.json')


def reconstruct_history(game, spec):
    """Only public cards/actions are replayed; private cards are dummy values."""
    from .modicum import native_from_code
    board = tuple(spec['board_cards'])
    dummy = tuple(c for c in range(52) if c not in board)[:4]
    cards = iter((*dummy, *board))
    state, events = game.new_initial_state(), []
    for code in spec['public_history']:
        if code == 0:
            state.apply_native_action(next(cards))
        else:
            native = native_from_code(code)
            events.append((state.decision_view(), native))
            state.apply_native_action(native)
    view = state.decision_view()
    if (view.board_cards != board or view.public_history != tuple(spec['public_history'])
            or view.actor != spec['actor'] or view.pot != spec['pot_chips']
            or view.stacks != tuple(spec['stacks_chips'])
            or view.contributions != tuple(spec['contributions_chips'])):
        raise AssertionError('Recorded public state was not reconstructed exactly')
    return state, events


def _matrix(oracle, view):
    from dataclasses import replace
    import numpy as np
    from .modicum import HANDS, HAND_ARRAY
    indices = np.flatnonzero(~np.isin(HAND_ARRAY, view.board_cards).any(axis=1))
    predictions = oracle.many([replace(view, hole_cards=HANDS[i]) for i in indices])
    matrix = np.zeros((len(HANDS), len(view.legal_mask)))
    rows = {}
    for index, row in zip(indices, predictions):
        rows[int(index)] = dict(row)
        for action, value in row.items():
            matrix[index, action] = value
    return matrix, rows, indices


def _action_column(matrix, view, native):
    """Independent reference for legal/off-menu action likelihood selection."""
    if native in view.native_actions:
        return matrix[:, view.native_actions.index(native)]
    raises = sorted(n for n, legal in zip(view.native_actions, view.legal_mask)
                    if legal and n is not None and n >= 2)
    if not raises or not view.min_raise_to <= native <= view.max_raise_to:
        raise ValueError('Invalid observed off-menu raise')
    if native <= raises[0] or native >= raises[-1]:
        nearest = raises[0] if native <= raises[0] else raises[-1]
        return matrix[:, view.native_actions.index(nearest)]
    lo, hi = max(n for n in raises if n < native), min(n for n in raises if n > native)
    coord = lambda n: math.log1p((n - max(view.contributions)) / view.pot)
    weight = (coord(native) - coord(lo)) / (coord(hi) - coord(lo))
    return (1 - weight) * matrix[:, view.native_actions.index(lo)] + weight * matrix[:, view.native_actions.index(hi)]


def check_recorded_position(blueprint, spec):
    import numpy as np
    from .game import load_hunl_game
    from .modicum import HAND_ARRAY, HAND_INDEX, public_context
    from .parallel_search import ParallelBlueprintOracle
    from .slumbot_search_policy import SlumbotCommittedBeliefs
    from .robust_range_policy import RobustRangeCommittedBeliefs
    game = load_hunl_game(tuple(spec['action_menu']))
    state, events = reconstruct_history(game, spec)
    view, started = state.decision_view(), time.monotonic()
    oracle = ParallelBlueprintOracle(blueprint, 100000, {})
    candidate = RobustRangeCommittedBeliefs(game, oracle, 1e-6)
    control = SlumbotCommittedBeliefs(game, oracle, 1e-6)
    identity = RobustRangeCommittedBeliefs(game, oracle, 1e-6, temperature=1., smoothing=1e-6)
    expected = {arm: np.ones((2, len(HAND_ARRAY))) for arm in ('candidate', 'control')}
    own_rows, maximum_error, off_menu_checks = [], 0., 0
    for past, native in events:
        base, rows, indices = _matrix(oracle, past)
        legal = np.flatnonzero(past.legal_mask)
        if past.actor == view.actor:
            actual = rows[HAND_INDEX[tuple(sorted(past.hole_cards))]]
            for beliefs in (candidate, control, identity):
                beliefs.commit_rows(past, rows, actual)
            matrices = {'candidate': base, 'control': base}
            own_rows.append((past, native))
        else:
            # Deliberately independent vectorized formula rather than calling
            # the candidate's transformation to compute its expected output.
            prior = base[np.ix_(indices, legal)]
            prior = prior / prior.sum(axis=1, keepdims=True)
            softened = prior ** (2. / 3.)
            softened /= softened.sum(axis=1, keepdims=True)
            candidate_rows, control_rows = np.zeros_like(base), np.zeros_like(base)
            candidate_rows[np.ix_(indices, legal)] = .98 * softened + .02 / len(legal)
            control_rows[np.ix_(indices, legal)] = (1 - 1e-6) * prior + 1e-6 / len(legal)
            matrices = {'candidate': candidate_rows, 'control': control_rows}
            np.testing.assert_allclose(candidate._rows(past).sum(axis=1)[indices], 1., atol=1e-12)
            if past.min_raise_to is not None:
                observed = next((n for n in range(past.min_raise_to, past.max_raise_to + 1)
                                 if n not in past.native_actions), None)
                if observed is not None:
                    for name, beliefs in (('candidate', candidate), ('control', control)):
                        np.testing.assert_allclose(beliefs.likelihood(past, observed),
                            _action_column(matrices[name], past, observed), atol=1e-12, rtol=1e-12)
                    np.testing.assert_array_equal(identity.likelihood(past, observed),
                                                  control.likelihood(past, observed))
                    off_menu_checks += 1
        for name, beliefs in (('candidate', candidate), ('control', control)):
            wanted = _action_column(matrices[name], past, native)
            actual = beliefs.likelihood(past, native)
            np.testing.assert_allclose(actual, wanted, atol=1e-12, rtol=1e-12)
            maximum_error = max(maximum_error, float(np.max(np.abs(actual - wanted))))
            expected[name][past.actor] *= wanted
            expected[name][past.actor] /= expected[name][past.actor].sum()
        np.testing.assert_array_equal(identity.likelihood(past, native), control.likelihood(past, native))
    blocked = np.isin(HAND_ARRAY, view.board_cards).any(axis=1)
    snapshots = {key: values.copy() for key, values in candidate.likelihood_cache.items()}
    for name, beliefs in (('candidate', candidate), ('control', control)):
        rebuilt, actual = beliefs.at(view)
        expected[name][:, blocked] = 0.
        expected[name] /= expected[name].sum(axis=1, keepdims=True)
        actual = actual / actual.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(actual, expected[name], atol=1e-12, rtol=1e-12)
        np.testing.assert_array_equal(actual[:, blocked], 0.)
        assert rebuilt.decision_view().public_history == view.public_history
    np.testing.assert_allclose(expected['candidate'][view.actor], expected['control'][view.actor], atol=1e-12)
    for key, saved in snapshots.items():
        np.testing.assert_array_equal(candidate.likelihood_cache[key], saved)
    for past, native in own_rows:
        np.testing.assert_array_equal(candidate.likelihood(past, native), control.likelihood(past, native))
        try:
            candidate.commit_rows(past, None, {1: 1.})
        except ValueError:
            pass
        else:
            raise AssertionError('A past committed action could be rewritten')
    return dict(position_id=spec['position_id'], passed=True, maximum_absolute_error=maximum_error,
        exact_public_history=True, own_commitments_unsmoothed=True, blockers_exact=True,
        disabled_correction_identity=True, immutable_past_actions=True,
        off_menu_interpolation_checks=off_menu_checks,
        posterior_diagnostics=candidate.last_range_diagnostics,
        diagnostics=candidate.diagnostics(), wall_seconds=time.monotonic() - started,
        public_action_count=len(events), blueprint_rows_evaluated=oracle.rows)


def check_known_opponent_models():
    """Known-policy diagnostics, never an admission test of playing strength."""
    import numpy as np
    from .robust_range_policy import transform_policy
    prior = np.array([.1, .2, .3, .4])
    blueprint = np.array([[.95, .04, .01], [.15, .8, .05], [.05, .15, .8], [.5, .1, .4]])
    robust = np.array([list(transform_policy(dict(enumerate(row)), (1, 1, 1)).values()) for row in blueprint])
    control = (1 - 1e-6) * blueprint + 1e-6 / 3
    truth_models = {'blueprint': blueprint, 'tempered': robust,
                    'uniform': np.ones_like(blueprint) / 3,
                    'raise_biased': blueprint * np.array([1., 1., 3.])}
    observed = (2, 1, 2)
    diagnostics = {}
    for name, truth in truth_models.items():
        truth = truth / truth.sum(axis=1, keepdims=True)
        true_posterior = prior.copy()
        posteriors = {'candidate': prior.copy(), 'control': prior.copy()}
        for action in observed:
            true_posterior *= truth[:, action]
            true_posterior /= true_posterior.sum()
            for arm, table in (('candidate', robust), ('control', control)):
                posteriors[arm] *= table[:, action]
                posteriors[arm] /= posteriors[arm].sum()
        direct = prior * np.prod(truth[:, observed], axis=1)
        direct /= direct.sum()
        np.testing.assert_allclose(true_posterior, direct, atol=1e-14)
        diagnostics[name] = {arm: dict(
            posterior_kl=float(np.sum(true_posterior * np.log(true_posterior / posterior))),
            expected_action_log_loss=float(-np.sum(prior[:, None] * truth * np.log(table))))
            for arm, table, posterior in (('candidate', robust, posteriors['candidate']),
                                           ('control', control, posteriors['control']))}
    assert diagnostics['tempered']['candidate']['posterior_kl'] < 1e-12
    assert diagnostics['blueprint']['control']['posterior_kl'] < 1e-8
    return dict(passed=True, observed_synthetic_actions=list(observed), diagnostics=diagnostics,
        interpretation='Four predeclared synthetic truths; correction can help or hurt. No selection, fitting or live opponent data.')


def _checks_worker(checkpoint, connection):
    try:
        if os.name == 'posix':
            os.setsid()  # Parent can also stop any compiler child on timeout.
        import torch
        torch.set_num_threads(1)
        from .play import Agent
        from . import parallel_range_search
        provenance = verify_sources()
        if hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() != CHECKPOINT_SHA256:
            raise ValueError('Preflight requires the frozen P368 checkpoint')
        backend = dict(metadata=parallel_range_search.warmup_compiled(),
                       verification=parallel_range_search.verify_backend())
        if backend['verification'].get('status') != 'VERIFIED':
            raise ValueError('Compiled numerical reference checks did not pass')
        histories = json.loads(HISTORIES.read_text())
        if len(histories['positions']) != 4:
            raise ValueError('Exactly four predeclared historical positions are required')
        blueprint = Agent('checkpoint', checkpoint=checkpoint).policy
        records = [check_recorded_position(blueprint, spec) for spec in histories['positions']]
        connection.send(dict(status='PASS', checks_passed=True, implementation=provenance,
            checkpoint_sha256=CHECKPOINT_SHA256, native_backend=backend,
            recorded_history_checks=records, known_opponent_models=check_known_opponent_models(),
            reference_histories_sha256=hashlib.sha256(HISTORIES.read_bytes()).hexdigest(),
            reference_history_scope=histories['scope'],
            slumbot_history_replay='UNAVAILABLE: downloaded analytical reports contain no public action histories',
            no_external_requests=True, no_fitted_parameters=True,
            interpretation='Numerical, identity, commitment and replay checks; not evidence of improved poker performance.'))
    except BaseException as exc:
        connection.send(dict(status='FAIL', checks_passed=False, error=f'{type(exc).__name__}: {exc}'))
    finally:
        connection.close()


def _stop(process):
    if process.pid is None:
        return True
    pid = process.pid
    group_failure = False

    def signal_group(sig):
        nonlocal group_failure
        if os.name != 'posix':
            return False
        # The production worker calls setsid(), so its private process group
        # has this exact id. Address that group directly: checking getpgid()
        # first races with child exit, and an already-exited root can leave a
        # compiler descendant in the same group. ESRCH is normal either way.
        try:
            os.killpg(pid, sig)
            return True
        except ProcessLookupError:
            return False
        except OSError:
            # Still stop/reap the directly owned child below. We cannot claim
            # complete descendant cleanup when signalling its group failed.
            group_failure = True
            return False

    process.join(timeout=.3)
    group_signalled = signal_group(signal.SIGTERM)
    if process.is_alive():
        if not group_signalled:
            try:
                process.terminate()
            except ProcessLookupError:
                pass
        process.join(timeout=1)
    # Signal the private group even if its leader has exited. No inherited
    # compiler process is permitted to outlive admission checks.
    signal_group(signal.SIGKILL)
    if process.is_alive():
        try:
            process.kill()
        except ProcessLookupError:
            pass
        process.join(timeout=1)
    return not process.is_alive() and not group_failure


def run_preflight(checkpoint, output, max_seconds=PREFLIGHT_MAX_SECONDS, *, _worker_target=None):
    """The parent enforces the cap independently of native compilation/checks."""
    if not math.isfinite(max_seconds) or not 0 < max_seconds <= PREFLIGHT_MAX_SECONDS:
        raise ValueError('Preflight budget must be positive and at most 900 seconds')
    started = time.monotonic()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    context = mp.get_context('spawn')
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_worker_target or _checks_worker, args=(str(checkpoint), send))
    report = dict(status='FAIL', checks_passed=False)
    names = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
    previous = {name: os.environ.get(name) for name in names}
    try:
        for name in names:
            os.environ[name] = '1'
        process.start()
        send.close()
        # Reserve time to join/terminate native workers inside the cap.
        deadline = started + max(0., max_seconds - 3.)
        while time.monotonic() < deadline:
            if receive.poll(min(.1, max(0., deadline - time.monotonic()))):
                report = receive.recv()
                break
            if process.exitcode is not None:
                raise RuntimeError(f'Preflight child exited without a report ({process.exitcode})')
        else:
            raise TimeoutError('Offline preflight exhausted its time budget')
    except BaseException as exc:
        report = dict(status='FAIL', checks_passed=False, error=f'{type(exc).__name__}: {exc}')
    finally:
        cleanup_error = None
        try:
            stopped = _stop(process)
        except BaseException as exc:
            stopped = False
            cleanup_error = f'{type(exc).__name__}: {exc}'
        finally:
            for connection in (receive, send):
                try:
                    connection.close()
                except OSError:
                    pass
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        if not isinstance(report, dict):
            report = dict(status='FAIL', checks_passed=False,
                          error='Invalid preflight worker report')
        if (report.get('status') not in ('PASS', 'FAIL')
                or type(report.get('checks_passed')) is not bool
                or (report.get('status') == 'PASS' and report.get('checks_passed') is not True)):
            report.update(status='FAIL', checks_passed=False,
                          error='Invalid preflight admission verdict')
        if cleanup_error is not None:
            report['worker_cleanup_error'] = cleanup_error
        report.update(workers_stopped=stopped, worker_exitcode=process.exitcode,
            wall_seconds=time.monotonic() - started, max_seconds=max_seconds)
        if not stopped or process.exitcode != 0 or report['wall_seconds'] > max_seconds:
            report.update(status='FAIL', checks_passed=False,
                worker_stop_or_budget_failure=True)
        temporary = output / 'engineering_preflight.json.tmp'
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        temporary.replace(output / 'engineering_preflight.json')
    return report


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-seconds', type=float, default=PREFLIGHT_MAX_SECONDS)
    result = run_preflight(**vars(parser.parse_args()))
    print(json.dumps({key: result.get(key) for key in ('status', 'checks_passed', 'workers_stopped', 'wall_seconds', 'error')}))
    raise SystemExit(0 if result['status'] == 'PASS' else 1)
