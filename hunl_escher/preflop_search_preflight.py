"""Fail-closed preflop qualification before any scored duplicate hands.

The fixed four opening contexts are engineering fixtures, not pilot hands.
Qualification uses no winnings and never lowers the support/stability gates.
Both arms retain the same balanced flop and compiled full-sweep late solver.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import time

import numpy as np

from .balanced_flop_preflight import _measure, verify_adapters
from .balanced_flop_evaluate import _live_group_members
from .combined_affinity import allocate_cpu_sets
from .modicum import normalise
from .river_sweep_preflight import fixed_position as _postflop_position
from .search_evaluate import _write_json
from .sweep_isolation_preflight import _blueprint_rows_match
from .preflop_search_evaluate import (ARMS, DEFAULT_SEED, _initialize,
    _process_peak_bytes, decision_guard, default_configurations, search_factory)

PREFLIGHT_REVISION = 1
PREFLIGHT_SEED = 2026122407
MAX_PREFLIGHT_SECONDS = 2700.
MEASUREMENT_SLOP_SECONDS = .25
LATE_PARITY_ITERATIONS = 64
FLOP_PARITY_BATCHES = 8
POSITIONS = tuple(dict(name=name, street=0, board=(), private_cards=(48, 49, 0, 1),
    actions=actions) for name, actions in (
        ('opening', ()), ('limped', ('check_call',)),
        ('open_raised', ('pot',)), ('reraised', ('pot', 'pot'))))
SHARED_POSITIONS = tuple(dict(name=name, street=street, board=(12, 25, 38, 7, 44),
    private_cards=(48, 49, 0, 1)) for name, street in
    (('flop', 1), ('turn', 2), ('river', 3)))


def fixed_position(game, spec):
    if spec['street']:
        return _postflop_position(game, spec)
    state = game.new_initial_state()
    for card in spec['private_cards']:
        state.apply_native_action(card)
    for name in spec['actions']:
        view = state.decision_view()
        action = view.action_menu.index(name)
        if not view.legal_mask[action]:
            raise ValueError('Preflop fixture action is not legal: ' + name)
        state.apply_native_action(view.native_actions[action])
    if state.is_terminal() or state.is_chance_node() or state.decision_view().street != 0:
        raise ValueError('Preflop fixture did not reach its intended decision')
    return state


def _validate_row(view, row):
    if (not isinstance(row, dict) or not row or
            abs(math.fsum(row.values()) - 1.) > 1e-8):
        raise ValueError('Played/committed row is not normalized')
    for action, value in row.items():
        if (not isinstance(action, (int, np.integer)) or isinstance(action, bool)
                or not 0 <= action < len(view.legal_mask) or not view.legal_mask[action]
                or not math.isfinite(value) or value < 0):
            raise ValueError('Played/committed row contains illegal or nonfinite mass')


def _verify_commit(policy, state, probabilities):
    """Check exact private-combination rows and frozen observed likelihoods."""
    from .modicum import HANDS, HAND_ARRAY, HAND_INDEX
    view = state.decision_view()
    index = HAND_INDEX[tuple(sorted(view.hole_cards))]
    committed = deepcopy(policy.last_rows)
    valid = np.flatnonzero(~np.isin(HAND_ARRAY, view.board_cards).any(axis=1))
    if committed is not None:
        if set(committed) != set(valid):
            raise ValueError('Committed model omitted exact compatible private combinations')
        for row in committed.values():
            _validate_row(view, row)
        if set(committed[index]) != set(probabilities) or any(
                abs(committed[index][a] - p) > 1e-10 for a, p in probabilities.items()):
            raise ValueError('Actual row differs from its all-hand commitment')
    likelihoods = {}
    for action, value in probabilities.items():
        native = view.native_actions[action]
        if value:
            state.clone().apply_native_action(native)
        likelihood = policy.beliefs.likelihood(view, native)
        if (likelihood.shape != (len(HANDS),) or not np.isfinite(likelihood).all()
                or np.any(likelihood < 0) or abs(float(likelihood[index]) - value) > 1e-10):
            raise ValueError('Exact-combination likelihood does not describe the played policy')
        if committed is not None and any(abs(likelihood[i] - committed[i].get(action, 0.)) > 1e-10
                                         for i in valid):
            raise ValueError('Hypothetical-hand likelihood differs from committed strategy')
        likelihoods[native] = likelihood.copy()
    if policy.last_rows != committed:
        raise ValueError('Likelihood query changed committed rows')
    # A later action freezes the previous public context, even if the child is
    # chance/terminal. observe() consumes only the public action history here.
    chosen = next(a for a, p in probabilities.items() if p > 0)
    after = state.clone()
    after.apply_native_action(view.native_actions[chosen])
    policy.beliefs.observe(replace(view, public_history=after._public_history))
    try:
        policy.beliefs.commit_rows(view, committed, probabilities)
    except ValueError:
        pass
    else:
        raise ValueError('An already observed action allowed retrospective rewriting')
    policy.beliefs.likelihood_cache.clear()
    for native, expected in likelihoods.items():
        if not np.array_equal(policy.beliefs.likelihood(view, native), expected):
            raise ValueError('Observed likelihood changed after cache eviction')
    return dict(immutable_actual_commit_verified=True, exact_combo_likelihood_verified=True,
        observed_action_immutable_verified=True, all_hand_commit_available=committed is not None,
        committed_private_combinations=0 if committed is None else len(committed),
        compatible_private_combinations=len(valid))


def _decision_record(game, blueprint, configurations, spec, *, worker_id, phase, arm):
    state = fixed_position(game, spec)
    view = state.decision_view()
    policy = search_factory(arm, game, blueprint, configurations[arm], PREFLIGHT_SEED)
    prior = normalise(blueprint.action_probabilities_from_view(view))
    started, cpu = time.monotonic(), time.process_time()
    try:
        with decision_guard():
            probabilities = policy.action_probabilities_from_view(view, decision_deadline=started + 60.)
        wall, cpu_seconds = time.monotonic() - started, time.process_time() - cpu
        _validate_row(view, probabilities)
        diagnostic = policy.diagnostics()
        mixture = (getattr(policy, 'last_turn_deployed_mixture', 0.) if view.street == 2
            else diagnostic.get({0:'preflop_mixture_sum', 1:'flop_mixture_sum', 3:'late_mixture_sum'}[view.street], 0.))
        record = dict(position=spec['name'], street=spec['street'], arm=arm,
            worker_id=worker_id, phase=phase, wall_seconds=wall, cpu_seconds=cpu_seconds,
            diagnostics=diagnostic, probabilities=probabilities,
            frozen_blueprint_probabilities=prior, deployed_search_mixture=mixture,
            solver_diagnostics=deepcopy(getattr(policy, 'last_solve_diagnostics', {})),
            branch_certificate=deepcopy(getattr(policy, 'last_preflop_certificate', None)),
            artifact_manifest_sha256=getattr(getattr(policy, 'artifacts', None), 'manifest_sha256', None),
            process_peak_rss_bytes=_process_peak_bytes())
        record.update(_verify_commit(policy, state, probabilities))
        return record
    finally:
        policy.close()


def _position_worker(checkpoint, configurations, specs, cpus, worker_id, phase,
                     barrier, messages, deadline):
    cleanup = False
    try:
        os.setsid()
        config = deepcopy(configurations)
        for value in config.values():
            value['seed'] = PREFLIGHT_SEED
            if phase == 'shared_parity':
                value['late_iterations'] = LATE_PARITY_ITERATIONS
                value['flop_max_batches'] = FLOP_PARITY_BATCHES
        from .combined_affinity import apply_cpu_set
        from .balanced_flop_rollouts import get_worker_pool
        from .preflop_rollouts import get_worker_pool as get_preflop_pool
        apply_cpu_set(cpus)
        game, blueprint = _initialize(checkpoint, config)
        children = []
        for getter in (get_worker_pool, get_preflop_pool):
            pool = getter(config['preflop']['parallel_rollout_workers'], action_menu=game.action_menu,
                deadline=deadline, feature_encoder_metadata=blueprint.feature_encoder.metadata())
            children.extend(pool.worker_pids)
        messages.put((worker_id, 'children', list(children)))
        barrier.wait(timeout=max(.01, min(120., deadline-time.monotonic())))
        for spec in specs:
            for arm in ARMS:
                if time.monotonic() + 75 >= deadline:
                    raise TimeoutError('Insufficient preflight budget for complete guarded decision')
                messages.put((worker_id, 'active', dict(position=spec['name'], arm=arm,
                    hard_deadline=time.monotonic() + 75.)))
                record = _decision_record(game, blueprint, config, spec,
                    worker_id=worker_id, phase=phase, arm=arm)
                record['cpu_affinity'] = list(cpus)
                messages.put((worker_id, 'record', record))
                barrier.wait(timeout=max(.01, min(120., deadline-time.monotonic())))
    except BaseException as exc:
        messages.put((worker_id, 'error', f'{type(exc).__name__}: {exc}'))
    finally:
        try:
            from .balanced_flop_rollouts import shutdown_worker_pools
            from .preflop_rollouts import shutdown_worker_pools as shutdown_preflop_pools
            # Do not short-circuit: both owned pools must be asked to stop.
            stopped = shutdown_worker_pools() is True
            preflop_stopped = shutdown_preflop_pools() is True
            cleanup = stopped and preflop_stopped
        except BaseException as exc:
            messages.put((worker_id, 'error', f'Rollout shutdown failed: {exc}'))
        messages.put((worker_id, 'done', dict(rollout_workers_stopped=cleanup)))


def _finite_at_least(value, minimum):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= minimum


def _assess_preflop(record, config, expected_manifest_sha256=None):
    failures, d = [], record.get('diagnostics', {})
    mixture = record.get('deployed_search_mixture')
    if record['arm'] == 'balanced_flop':
        if d.get('searched_decisions', 0) or mixture != 0:
            failures.append('control unexpectedly searched before the flop')
        if not _blueprint_rows_match(record.get('frozen_blueprint_probabilities'), record.get('probabilities')):
            failures.append('control preflop action differs from normalized P368')
        return failures
    if d.get('preflop_searched_decisions') != 1 or d.get('preflop_fallback_decisions', 0) != 0:
        failures.append('fixed preflop candidate did not deploy accepted search')
    if d.get('preflop_backend_pending_minibatch', 0):
        failures.append('incomplete preflop update remained pending')
    if not _finite_at_least(mixture, 1e-12) or mixture > config['early_max_mixture'] + 1e-10:
        failures.append('accepted preflop policy was not conservatively deployed')
    if not record.get('all_hand_commit_available') or record.get('committed_private_combinations') != 1326:
        failures.append('accepted preflop search lacks all 1326 committed combination rows')
    certificate = record.get('branch_certificate') or {}
    reuse = d.get('preflop_reused_certified_search', 0)
    prepared = certificate.get('source') == 'prepared_exact_belief'
    if reuse or prepared:
        digest = record.get('artifact_manifest_sha256')
        if (reuse != 1 or not prepared or certificate.get('exact_belief_match') is not True
                or not isinstance(digest, str) or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest)
                or certificate.get('artifact_manifest_sha256') != digest
                or (expected_manifest_sha256 is not None and digest != expected_manifest_sha256)):
            failures.append('prepared search lacks exact-belief/artifact provenance')
        count = d.get('preflop_preparation_completed_batches')
        if (not _finite_at_least(count, config['early_min_updates'])
                or certificate.get('completed_batches') != count
                or d.get('preflop_completed_batches', 0) != 0):
            failures.append('prepared search work is missing or was miscounted as live learning')
    else:
        if not _finite_at_least(d.get('preflop_completed_batches'), config['early_min_updates']):
            failures.append('preflop_completed_batches below admission threshold')
        if not _finite_at_least(d.get('preflop_stability_checks'), config['flop_stability_window'] + 1):
            failures.append('preflop_stability_checks below admission threshold')
    for key, minimum in (('preflop_actual_class_updates', config['early_min_updates']),
                         ('preflop_actual_class_ess', config['flop_branch_min_ess'])):
        if not _finite_at_least(d.get(key), minimum):
            failures.append(key + ' below admission threshold')
    if certificate.get('support_passed') is not True or certificate.get('stability_passed') is not True:
        failures.append('preflop support/stability certificate did not pass')
    for key, minimum in (('coverage_min', config['flop_branch_min_coverage']), ('ess_min', 0.)):
        if not _finite_at_least(certificate.get(key), minimum):
            failures.append('preflop certificate ' + key + ' below threshold')
    tv = certificate.get('tv_max')
    if not _finite_at_least(tv, 0.) or tv > config['flop_stability_tolerance']:
        failures.append('consequential preflop strategies did not stabilize')
    branches = certificate.get('branches')
    if not isinstance(branches, list) or not branches:
        failures.append('consequential preflop branch evidence missing')
    else:
        for branch in branches:
            if (not isinstance(branch, dict)
                    or not _finite_at_least(branch.get('supported_mass'), config['flop_branch_min_coverage'])
                    or branch.get('stability_ready') is not True
                    or not _finite_at_least(branch.get('strategy_tv'), 0.)
                    or branch['strategy_tv'] > config['flop_stability_tolerance']):
                failures.append('consequential preflop branch failed its support/stability gate')
    return failures


def assess_measurements(measurements, configurations=None, *, artifact_manifest_sha256=None):
    config = (default_configurations() if configurations is None else configurations)['preflop']
    if (not isinstance(measurements, list) or len(measurements) != 2 or
            {m.get('phase') for m in measurements} != {'production', 'shared_parity'}):
        return dict(status='FAIL', admission_gate_passed=False, selected_layout=None,
            failures=['Both preflop production and equal-work shared-street phases are required'])
    failures, parity, accepted, prepared_counts, fresh_counts = [], [], {}, {}, {}
    for measurement in measurements:
        phase = measurement['phase']
        specs = POSITIONS if phase == 'production' else SHARED_POSITIONS
        records = measurement.get('records', [])
        if measurement.get('workers') != 2 or measurement.get('threads') != 12:
            failures.append(phase + ': wrong fixed 2x12 layout')
        if measurement.get('error'):
            failures.append(phase + ': ' + str(measurement['error']))
        if measurement.get('workers_stopped') is not True or measurement.get('rollout_cleanup_verified') is not True:
            failures.append(phase + ': parent/descendant shutdown unverified')
        expected = {(w, s['name'], arm) for w in range(2) for s in specs for arm in ARMS}
        actual = [(r.get('worker_id'), r.get('position'), r.get('arm')) for r in records]
        if set(actual) != expected or len(actual) != len(expected):
            failures.append(phase + ': incomplete or duplicate fixed cases')
        by_name = {s['name']:s for s in specs}
        affinity = {}
        for row in records:
            label = f"{phase}/{row.get('position')}/{row.get('arm')}"
            spec = by_name.get(row.get('position'))
            if spec is None or spec['street'] != row.get('street') or row.get('arm') not in ARMS:
                failures.append(label + ': invalid fixed position')
                continue
            cpus = row.get('cpu_affinity', [])
            if len(cpus) != 12 or len(set(cpus)) != 12:
                failures.append(label + ': twelve distinct CPUs were not verified')
            previous = affinity.setdefault(row.get('worker_id'), set(cpus))
            if previous != set(cpus):
                failures.append(label + ': CPU allocation changed')
            wall = row.get('wall_seconds')
            if not _finite_at_least(wall, 0.) or wall > 60. + MEASUREMENT_SLOP_SECONDS:
                failures.append(label + ': invalid or over-budget decision latency')
            for key in ('immutable_actual_commit_verified', 'exact_combo_likelihood_verified',
                        'observed_action_immutable_verified'):
                if row.get(key) is not True:
                    failures.append(label + ': ' + key + ' missing')
            if not _blueprint_rows_match(row.get('probabilities'), row.get('probabilities')):
                failures.append(label + ': played probability row is missing, invalid or unnormalized')
            d = row.get('diagnostics', {})
            if any(d.get(k, 0) for k in ('stop_finalization_time_limit', 'late_stop_nonfinite_update',
                    'late_rejected_nonfinite', 'preflop_backend_pending_minibatch', 'flop_backend_pending_minibatch')):
                failures.append(label + ': incomplete/nonfinite update or finalization overrun')
            mix = row.get('deployed_search_mixture')
            if not _finite_at_least(mix, 0.) or mix > 1:
                failures.append(label + ': invalid deployed mixture')
            if phase == 'production':
                if row.get('compatible_private_combinations') != 1326:
                    failures.append(label + ': preflop ranges lost exact private combinations')
                failures.extend(label + ': ' + why for why in _assess_preflop(row, config, artifact_manifest_sha256))
        allocations = list(affinity.values())
        if any(a & b for i, a in enumerate(allocations) for b in allocations[i+1:]):
            failures.append(phase + ': CPU allocations overlap')
        for worker in range(2):
            if phase == 'production':
                rows = [r for r in records if r.get('worker_id') == worker and r.get('arm') == 'preflop']
                accepted[str(worker)] = sum(r.get('diagnostics', {}).get('preflop_searched_decisions', 0) for r in rows)
                if accepted[str(worker)] != len(POSITIONS):
                    failures.append(f'worker{worker}: every fixed preflop context must deploy search')
                fresh = [r for r in rows if not r.get('diagnostics', {}).get('preflop_reused_certified_search', 0)]
                prepared_counts[str(worker)] = len(rows)-len(fresh)
                fresh_counts[str(worker)] = len(fresh)
                if fresh and not any(r.get('diagnostics', {}).get('preflop_rollout_peak_active_workers', 0) >= 2
                        and r.get('diagnostics', {}).get('preflop_rollout_worker_tasks', 0) >= 2
                        and r.get('diagnostics', {}).get('preflop_rollout_worker_cpu_seconds', 0.) > 0 for r in fresh):
                    failures.append(f'worker{worker}: parallel preflop continuation work unverified')
            else:
                for spec in specs:
                    rows = [r for r in records if r.get('worker_id') == worker and r.get('position') == spec['name']]
                    if len(rows) != 2 or {r.get('arm') for r in rows} != set(ARMS):
                        continue
                    counter = 'flop_completed_batches' if spec['street'] == 1 else 'late_completed_iterations'
                    target = FLOP_PARITY_BATCHES if spec['street'] == 1 else LATE_PARITY_ITERATIONS
                    if any(r.get('diagnostics', {}).get(counter) != target for r in rows):
                        failures.append(f"worker{worker}/{spec['name']}: common fixed work did not finish")
                    if any(r.get('diagnostics', {}).get('preflop_searched_decisions', 0) for r in rows):
                        failures.append(f"worker{worker}/{spec['name']}: fresh postflop fixture invoked preflop search")
                    admission = ('flop_searched_decisions' if spec['street'] == 1 else 'searched_decisions')
                    if (len({r.get('diagnostics', {}).get(admission, 0) for r in rows}) != 1 or
                            abs(rows[0].get('deployed_search_mixture', 0)-rows[1].get('deployed_search_mixture', 0)) > 1e-10):
                        failures.append(f"worker{worker}/{spec['name']}: shared search admission differs")
                    left, right = ({str(a):float(p) for a,p in r.get('probabilities', {}).items()} for r in rows)
                    difference = max((abs(left.get(a, 0.)-right.get(a, 0.)) for a in set(left)|set(right)), default=math.inf)
                    parity.append(dict(worker_id=worker, position=spec['name'], max_action_difference=difference,
                        fixed_work=target, both_deployed_search=all(r.get('diagnostics', {}).get(admission, 0) == 1 for r in rows)))
                    if not math.isfinite(difference) or difference > 1e-10:
                        failures.append(f"worker{worker}/{spec['name']}: shared postflop strategy differs")
    return dict(status='FAIL' if failures else 'PASS', admission_gate_passed=not failures,
        selected_layout=None if failures else dict(workers=2, threads=12), failures=failures,
        accepted_fixed_preflops_by_worker=accepted, shared_street_parity=parity,
        prepared_exact_belief_positions_by_worker=prepared_counts,
        fresh_preflop_positions_by_worker=fresh_counts,
        reused_preparation_is_live_learning=False,
        performance_gate=False, score_dependent_gate=False,
        interpretation='Correctness and deployment checks, not a full-game convergence or strength guarantee.')


def verify_expired_decision(checkpoint, configurations):
    """Expired actual decision must commit P368, never an incomplete search."""
    from .checkpointing import LoadedHUNLPolicy, load_checkpoint_payload
    from .game import load_hunl_game
    payload = load_checkpoint_payload(checkpoint)
    game = load_hunl_game(payload['game']['action_menu'])
    blueprint = LoadedHUNLPolicy(game, checkpoint)
    state = fixed_position(game, POSITIONS[0])
    view = state.decision_view()
    policy = search_factory('preflop', game, blueprint, configurations['preflop'], PREFLIGHT_SEED)
    started = time.monotonic()
    try:
        with decision_guard():
            row = policy.action_probabilities_from_view(view, decision_deadline=started - 1.)
        d = policy.diagnostics()
        if (not _blueprint_rows_match(blueprint.action_probabilities_from_view(view), row)
                or policy.last_rows is not None or d.get('preflop_searched_decisions', 0)
                or d.get('preflop_fallback_decisions') != 1
                or d.get('preflop_backend_pending_minibatch', 0)):
            raise AssertionError('Expired preflop decision did not cleanly fall back to frozen P368')
        record = _verify_commit(policy, state, row)
        return dict(status='VERIFIED', elapsed_seconds=time.monotonic()-started,
                    expired_decision_deployed_normalized_P368=True, **record)
    finally:
        policy.close()



def _verify_sequential_policy(policy, game, *, deadline=math.inf):
    """An isolated cached root cannot override ranges from earlier own play."""
    from .preflop_artifacts import normalized_reach, public_key
    state = fixed_position(game, POSITIONS[0])
    opening = state.decision_view()
    _, opening_reach = policy.beliefs.at(opening)
    if policy.artifacts.matching_solution(opening, opening_reach) is None:
        raise AssertionError('Sequential fixture requires the qualified prepared opening')
    started = time.monotonic()
    with decision_guard():
        played = policy.action_probabilities_from_view(opening,
            decision_deadline=min(deadline, started + 60.))
    if (policy.diagnostics().get('preflop_reused_certified_search') != 1
            or policy.diagnostics().get('preflop_searched_decisions') != 1):
        raise AssertionError('Sequential fixture did not deploy the prepared opening')
    opening_rows = deepcopy(policy.last_rows)
    pot = opening.action_menu.index('pot')
    native = opening.native_actions[pot]
    if not opening.legal_mask[pot] or played.get(pot, 0.) <= 0:
        raise AssertionError('Fixed sequential pot-open has no legal deployed probability')
    likelihood_before = policy.beliefs.likelihood(opening, native).copy()
    state.apply_native_action(native)
    opponent = state.decision_view()
    response = opponent.action_menu.index('pot')
    if not opponent.legal_mask[response]:
        raise AssertionError('Fixed sequential pot-reraise is not legal')
    state.apply_native_action(opponent.native_actions[response])
    reraised = state.decision_view()
    saved = policy.artifacts.priors.get(public_key(reraised.public_history), {}).get('certified_solution')
    if saved is None or policy.artifacts.matching_solution(reraised, saved['reach']) is None:
        raise AssertionError('Sequential fixture requires a certified isolated reraised root')
    _, actual_reach = policy.beliefs.at(reraised)
    delta = float(np.max(np.abs(normalized_reach(actual_reach)-normalized_reach(saved['reach']))))
    if not math.isfinite(delta) or delta <= 1e-12:
        raise AssertionError('Fixed opening did not produce distinguishable sequential beliefs')
    if policy.artifacts.matching_solution(reraised, actual_reach) is not None:
        raise AssertionError('Prepared isolated reraised strategy was reused after own ranges changed')
    # Observed opening probabilities must remain frozen despite encountering
    # another prepared root. Cache eviction ensures this tests saved models.
    policy.beliefs.likelihood_cache.clear()
    if not np.array_equal(policy.beliefs.likelihood(opening, native), likelihood_before):
        raise AssertionError('Sequential range reconstruction changed the opening likelihood')
    try:
        policy.beliefs.commit_rows(opening, opening_rows, played)
    except ValueError:
        pass
    else:
        raise AssertionError('Sequential opening action allowed retrospective rewriting')
    before = policy.diagnostics()
    with decision_guard():
        fallback = policy.action_probabilities_from_view(reraised, decision_deadline=time.monotonic()-1.)
    after = policy.diagnostics()
    if (not _blueprint_rows_match(policy.blueprint.action_probabilities_from_view(reraised), fallback)
            or policy.last_rows is not None
            or after.get('preflop_reused_certified_search', 0) != before.get('preflop_reused_certified_search', 0)
            or after.get('preflop_searched_decisions', 0) != before.get('preflop_searched_decisions', 0)
            or after.get('preflop_fallback_decisions', 0) != before.get('preflop_fallback_decisions', 0)+1):
        raise AssertionError('Sequential expired decision did not preserve a clean P368 fallback')
    policy.beliefs.likelihood_cache.clear()
    if not np.array_equal(policy.beliefs.likelihood(opening, native), likelihood_before):
        raise AssertionError('Later fallback rewrote the observed opening likelihood')
    return dict(status='VERIFIED', elapsed_seconds=time.monotonic()-started,
        path=['pot','pot'], isolated_prepared_root_was_available=True,
        sequential_exact_belief_max_difference=delta,
        changed_belief_reuse_rejected=True, opening_likelihood_immutable=True,
        later_expired_decision_used_P368=True, additional_live_solves=0,
        interpretation='Isolated prepared roots are not guaranteed to match ranges reached after candidate actions.')


def verify_sequential_beliefs(checkpoint, configurations, *, deadline=math.inf):
    from .checkpointing import LoadedHUNLPolicy, load_checkpoint_payload
    from .game import load_hunl_game
    payload = load_checkpoint_payload(checkpoint)
    game = load_hunl_game(payload['game']['action_menu'])
    blueprint = LoadedHUNLPolicy(game, checkpoint)
    policy = search_factory('preflop', game, blueprint, configurations['preflop'], PREFLIGHT_SEED)
    try:
        return _verify_sequential_policy(policy, game, deadline=deadline)
    finally:
        policy.close()

def _backend_worker(connection, checkpoint, configurations, cpus, deadline):
    try:
        os.setsid()
        from .combined_affinity import apply_cpu_set
        from . import combined_range_search, flop_solver
        from .checkpointing import LoadedHUNLPolicy, load_checkpoint_payload
        from .game import load_hunl_game
        from .modicum import BlueprintOracle
        from .preflop_validation import verify_preflop_continuations
        apply_cpu_set(cpus)
        backends = {name: dict(metadata=backend.warmup_compiled(), verification=backend.verify_backend())
                    for name, backend in (('combined', combined_range_search), ('flop', flop_solver))}
        balanced = verify_adapters(checkpoint, configurations, deadline=deadline)
        payload = load_checkpoint_payload(checkpoint)
        game = load_hunl_game(payload['game']['action_menu'])
        blueprint = LoadedHUNLPolicy(game, checkpoint)
        oracle = BlueprintOracle(blueprint, configurations['preflop']['policy_cache_size'])
        oracle.deadline = deadline
        preflop = verify_preflop_continuations(oracle, game, workers=2, seed=PREFLIGHT_SEED, deadline=deadline)
        expired = verify_expired_decision(checkpoint, configurations)
        sequential = verify_sequential_beliefs(checkpoint, configurations, deadline=deadline)
        connection.send(dict(backends=backends, adapter_validation=balanced,
                             preflop_adapter_validation=preflop, deadline_validation=expired,
                             sequential_belief_validation=sequential))
    except BaseException as exc:
        connection.send(dict(error=f'{type(exc).__name__}: {exc}'))
    finally:
        from .balanced_flop_rollouts import shutdown_worker_pools
        from .preflop_rollouts import shutdown_worker_pools as shutdown_preflop_pools
        shutdown_worker_pools()
        shutdown_preflop_pools()
        connection.close()


def _verify_backends(checkpoint, configurations, cpus, deadline):
    context = mp.get_context('spawn')
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_backend_worker, args=(send, str(checkpoint), configurations, cpus[:12], deadline))
    result = {}
    names = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
    old = {name:os.environ.get(name) for name in names}
    try:
        for name in names:
            os.environ[name] = '1'
        process.start()
        send.close()
        while time.monotonic() < deadline:
            if receive.poll(min(.1, max(0., deadline-time.monotonic()))):
                result = receive.recv()
                break
            if process.exitcode is not None:
                raise RuntimeError(f'Backend worker exited unexpectedly ({process.exitcode})')
        else:
            raise TimeoutError('Backend verification exceeded the bounded preflight')
    except BaseException as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        if process.pid is not None:
            process.join(timeout=.5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if process.is_alive():
                process.kill()
                process.join(timeout=2)
            stop_deadline = time.monotonic()+2.
            while _live_group_members({process.pid}) and time.monotonic() < stop_deadline:
                time.sleep(.01)
        result['workers_stopped'] = (process.pid is None or
            (not process.is_alive() and not _live_group_members({process.pid})))
        receive.close()
        send.close()
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return result


def run_preflight(checkpoint, output, *, max_seconds=MAX_PREFLIGHT_SECONDS, artifact_directory=''):
    from .checkpointing import sha256_file
    if not math.isfinite(max_seconds) or not 0 < max_seconds <= MAX_PREFLIGHT_SECONDS:
        raise ValueError('Preflight budget must be positive and at most 2700 seconds')
    started = time.monotonic()
    deadline = started + max_seconds - 10.
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / 'engineering_preflight.json'
    if target.exists():
        raise FileExistsError('Preflight exists; no automatic rerun')
    config = default_configurations(threads=12, artifact_directory=artifact_directory)
    report = dict(status='FAIL', admission_gate_passed=False, revision=PREFLIGHT_REVISION,
        workers_stopped=True, checkpoint_sha256=sha256_file(checkpoint), seed=PREFLIGHT_SEED,
        scoring_seed=DEFAULT_SEED, positions=list(POSITIONS), shared_positions=list(SHARED_POSITIONS),
        maximum_seconds=max_seconds, measurements=[], fixed_positions_are_not_pilot_hands=True,
        production_context_scope='Four isolated contexts reconstructed from frozen P368 history likelihoods; '
            'these do not guarantee prepared-strategy reuse after the candidate takes an earlier action.',
        score_dependent_gate=False, performance_gate=False, decision_seconds=60., selected_layout=None,
        artifact_directory=str(artifact_directory), measurement_tolerance_seconds=MEASUREMENT_SLOP_SECONDS,
        measurement_tolerance_scope='Scheduler measurement tolerance only; policies retain strict 60-second deadlines.')
    try:
        from .preflop_preparation import validate_artifact
        if not artifact_directory:
            raise ValueError('Separately validated frozen preparation artifact is required')
        manifest = validate_artifact(artifact_directory, checkpoint_hash=report['checkpoint_sha256'])
        report['artifact_manifest_sha256'] = sha256_file(Path(artifact_directory) / 'manifest.json')
        report['artifact_validation'] = manifest
        allocations = allocate_cpu_sets(2, 12)
        cpus = [cpu for group in allocations for cpu in group]
        report['cpu_allocations'] = allocations
        backend = _verify_backends(checkpoint, config, cpus, deadline)
        report['backend_verification'] = backend
        report['workers_stopped'] &= backend.get('workers_stopped') is True
        if backend.get('error') or not report['workers_stopped']:
            raise RuntimeError(backend.get('error', 'Backend workers did not stop'))
        if (any(backend.get('backends', {}).get(name, {}).get('verification', {}).get('status') != 'VERIFIED'
                for name in ('combined', 'flop'))
                or backend.get('adapter_validation', {}).get('status') != 'VERIFIED'
                or backend.get('adapter_validation', {}).get('workers_stopped') is not True
                or backend.get('preflop_adapter_validation', {}).get('status') != 'VERIFIED'
                or backend.get('preflop_adapter_validation', {}).get('checks', {}).get('workers_stopped') is not True
                or backend.get('deadline_validation', {}).get('status') != 'VERIFIED'
                or backend.get('sequential_belief_validation', {}).get('status') != 'VERIFIED'):
            raise RuntimeError('Numerical, continuation adapter, cancellation or shutdown verification failed')
        _write_json(output / 'backend_verification.json', dict(status='VERIFIED', **backend))
        for phase, specs in (('production', POSITIONS), ('shared_parity', SHARED_POSITIONS)):
            measurement = _measure(checkpoint, config, phase=phase, workers=2,
                cpus=cpus, deadline=deadline, specs=specs, worker_target=_position_worker)
            report['measurements'].append(measurement)
            report['workers_stopped'] &= measurement.get('workers_stopped') is True
            _write_json(target, report)
            if measurement.get('error') or not report['workers_stopped']:
                raise RuntimeError(measurement.get('error', 'Measurement workers did not stop'))
        report.update(assess_measurements(report['measurements'], config,
            artifact_manifest_sha256=report['artifact_manifest_sha256']))
        if report['admission_gate_passed']:
            # Validate immutability again after all qualification work.
            validate_artifact(artifact_directory, checkpoint_hash=report['checkpoint_sha256'],
                expected_manifest_sha256=report['artifact_manifest_sha256'])
            report['configurations'] = config
    except BaseException as exc:
        report.update(status='FAIL', admission_gate_passed=False, selected_layout=None,
                      error=f'{type(exc).__name__}: {exc}')
    finally:
        report['elapsed_seconds'] = time.monotonic()-started
        _write_json(target, report)
    return report
