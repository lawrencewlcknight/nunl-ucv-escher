"""Bounded offline preparation for the frozen P368 preflop-search experiment.

Preparation learns strategy priors, not live visit counts. Exact-card payoff
cells are selected without looking at outcomes, refined with independent board
samples, and checked against a separate holdout. Cache accuracy affects the
variance of the live randomized residual estimator, never its expectation.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import time
from types import SimpleNamespace

import numpy as np

from .preflop_artifacts import (
    POLICY_SHA256, REVISION, PreparationCells, cell_key, digest, public_key, validate_solution,
)
from .preflop_search_config import (
    PREPARATION_MAX_SECONDS, PREPARATION_SEED, PREPARATION_POLICY_SECONDS,
    PREPARATION_CACHE_SECONDS, PREPARATION_VALIDATION_SECONDS,
    PREPARATION_CACHE_CELLS, PREPARATION_CACHE_SAMPLES, PREPARATION_HOLDOUT_SAMPLES,
    PREFLOP_DEFAULTS,
)

PREPARATION_REVISION = 1
ROOTS = (('opening', ()), ('limped', ('check_call',)), ('opened', ('pot',)),
         ('reraised', ('pot', 'pot')))
CHECKS = ('checkpoint_identity', 'all_root_learning_certificates', 'certified_offline_solutions',
          'cache_descriptors_valid', 'refinement_sample_counts',
          'holdout_sample_counts', 'holdout_statistical_checks',
          'unbiased_cache_identity', 'downstream_probe_complete', 'workers_stopped')


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def _remaining(deadline, required=0.):
    left = deadline - time.monotonic()
    if left <= required:
        raise TimeoutError('Preflop preparation stage exhausted its independent wall budget')
    return left


def _load(checkpoint):
    import torch
    from .checkpointing import load_checkpoint_payload, LoadedHUNLPolicy
    from .game import load_hunl_game
    torch.set_num_threads(1)
    payload = load_checkpoint_payload(checkpoint)
    game = load_hunl_game(payload['game']['action_menu'])
    return game, LoadedHUNLPolicy(game, checkpoint)


def _configuration(**changes):
    from .preflop_search import PreflopSearchConfig
    from .sweep_isolation_evaluate import default_configurations
    values = default_configurations(12)['balanced_flop']
    values.update(changes)
    return PreflopSearchConfig(**values)


def _prepare_priors(game, blueprint, *, deadline):
    from .preflop_search import PreflopSearchPolicy
    from .preflop_rollouts import get_worker_pool
    from .preflop_validation import fixed_position
    from .throughput_search_evaluate import decision_guard
    get_worker_pool(10, action_menu=game.action_menu, deadline=deadline,
                    feature_encoder_metadata=blueprint.feature_encoder.metadata())
    priors, cells, records = {}, {}, []
    for number, (name, actions) in enumerate(ROOTS):
        # One twelve-CPU team, four serial root solves. Offline allowances are
        # explicitly separate from the sixty-second live-decision contract.
        allowance = max(0., (_remaining(deadline, 10.) - 10.) / (len(ROOTS) - number))
        state = fixed_position(game, actions=tuple(game.action_menu.index(a) for a in actions))
        collector = PreparationCells(capacity=PREPARATION_CACHE_CELLS // len(ROOTS))
        config = _configuration(seed=PREPARATION_SEED + number,
                                max_decision_seconds=allowance)
        policy = PreflopSearchPolicy(game, blueprint, config, preparation_cells=collector)
        started = time.monotonic()
        try:
            with decision_guard(seconds=min(allowance + 5., _remaining(deadline))):
                policy.action_probabilities_from_view(state.decision_view(),
                                                      decision_deadline=started + allowance)
            certificate = policy.last_preflop_certificate
            diagnostic = policy.diagnostics()
            solution = getattr(policy, 'last_preparation_solution', None)
            if solution is not None:
                validate_solution(solution)
            passed = bool(certificate and certificate.get('support_passed') is True
                          and certificate.get('stability_passed') is True
                          and diagnostic.get('preflop_completed_batches', 0) >= config.early_min_updates
                          and diagnostic.get('preflop_accepted', 0) > 0 and solution is not None)
            records.append(dict(root=name, public_history=list(state._public_history),
                allowance_seconds=allowance, elapsed_seconds=time.monotonic() - started,
                passed=passed, certificate=certificate, diagnostics=diagnostic,
                selected_cells=len(collector.rows), certified_solution_available=solution is not None))
            for key, row in policy.last_preparation_priors.items():
                # A directly solved root owns its certified row. A descendant
                # table from another solve must not replace that root solution.
                if key not in priors or ('certified_solution' not in priors[key]
                        and row['preparation_updates'] > priors[key]['preparation_updates']):
                    priors[key] = row
            root_key = public_key(state._public_history)
            if solution is not None:
                root_row = dict(policy.last_preparation_priors[root_key])
                root_row['certified_solution'] = solution
                priors[root_key] = root_row
            for descriptor in collector.rows.values():
                cells[cell_key(descriptor)] = descriptor
        finally:
            policy.close()
    descriptors = sorted(cells.values(), key=lambda row: hashlib.sha256(cell_key(row).encode()).hexdigest())
    if len(descriptors) != PREPARATION_CACHE_CELLS:
        raise ValueError(f'Only {len(descriptors)} of {PREPARATION_CACHE_CELLS} independent selected cache descriptors were collected')
    if not all(record['passed'] for record in records):
        error = ValueError('An offline preflop root failed branch support or strategy stability')
        error.preparation_records = records
        raise error
    return priors, descriptors, records


def _state_from_descriptor(game, descriptor):
    from .modicum import rebuild_public
    cards = descriptor['cards']
    if len(cards) != 4 or len(set(cards)) != 4 or any(type(c) is not int or not 0 <= c < 52 for c in cards):
        raise ValueError('Invalid exact-card preparation descriptor')
    if len(descriptor['choices']) != 2 or any(type(c) is not int or c not in range(4) for c in descriptor['choices']):
        raise ValueError('Invalid bilateral continuation choices')
    state = rebuild_public(game, descriptor['history'], (), (cards[:2], cards[2:]))
    if state.is_terminal() or state.is_chance_node() or len(state._cards) != 4:
        raise ValueError('Cache descriptor root is not a live preflop decision')
    boundary = state.clone()
    for action in descriptor['path']:
        if type(action) is not int:
            raise ValueError('Noninteger abstract action in preparation descriptor')
        boundary.apply_action(action)
    if not boundary.is_chance_node() or len(boundary._cards) != 4:
        raise ValueError('Cache descriptor does not end at flop chance')
    return state


def _sample_cells(game, blueprint, descriptors, count, *, seed, deadline):
    from .modicum import BlueprintOracle
    from .preflop_rollouts import PreflopContinuations, get_worker_pool
    if type(count) is not int or count < 2:
        raise ValueError('At least two independent payoff samples are required')
    oracle = BlueprintOracle(blueprint, 100000)
    oracle.deadline = deadline
    pool = get_worker_pool(10, action_menu=game.action_menu, deadline=deadline,
                           feature_encoder_metadata=blueprint.feature_encoder.metadata())
    all_values, diagnostics = {}, []
    # Bound active worlds and temporary exact states. Every cell receives its
    # prespecified sample count, irrespective of observed returns/variance.
    for offset in range(0, len(descriptors), 16):
        _remaining(deadline)
        rows = descriptors[offset:offset + 16]
        samples = [_state_from_descriptor(game, row) for row in rows]
        tree = SimpleNamespace(boundaries={i: tuple(row['path']) for i, row in enumerate(rows)})
        requests = np.asarray([[i, i, *row['choices']] for i, row in enumerate(rows)], dtype=np.int64)
        units = [[] for _ in rows]
        complete = 0
        while complete < count:
            _remaining(deadline)
            repetitions = min(64, count - complete)
            if repetitions == 1:
                raise ValueError('Preparation sample blocks must contain at least two draws')
            evaluator = PreflopContinuations(oracle, tree, seed=seed + offset,
                repetitions=repetitions, workers=10, pool=pool,
                uncertainty_stride=0, deadline=deadline)
            try:
                evaluator.evaluate(samples, requests, nonce=complete)
                for index, request in enumerate(requests):
                    estimate = evaluator.last_estimates[tuple(map(int, request))]
                    fresh = estimate['primary_unit_values_bb']
                    if len(fresh) != repetitions or not np.isfinite(fresh).all():
                        raise ValueError('Missing independent primary payoff units')
                    units[index].extend(map(float, fresh))
                diagnostics.append(evaluator.diagnostics())
            finally:
                evaluator.close()
            complete += repetitions
        for descriptor, values in zip(rows, units):
            array = np.asarray(values)
            if len(array) != count or np.any(np.abs(array) > 200. + 1e-9):
                raise ValueError('Invalid payoff count or poker settlement bound')
            all_values[cell_key(descriptor)] = dict(descriptor=descriptor, samples=count,
                mean_bb=float(array.mean()), se_bb=float(array.std(ddof=1) / math.sqrt(count)),
                sample_variance_bb2=float(array.var(ddof=1)),
                independent_seed=seed + offset, primary_nonce_schedule=list(range(0, count, 64)))
    return all_values, diagnostics


def _empirical_bernstein_radius(row, delta):
    """Finite bounded-IID mean bound using unbiased sample variance.

    Payoffs are in [-200,200] bb. The union bound applies to both independently
    estimated means of every selected cell. This conservative check is not a
    claim that the cache is accurate to this radius in live play.
    """
    n, variance = row['samples'], row['sample_variance_bb2']
    term = math.log(2. / delta)
    return math.sqrt(2. * variance * term / n) + 7. * 400. * term / (3. * (n - 1))


def _assess_holdout(payoffs, holdout):
    if not payoffs or set(payoffs) != set(holdout):
        raise ValueError('Holdout cells do not match the frozen selection')
    rows, failures = [], []
    delta = .05 / (2 * len(payoffs))
    for key in payoffs:
        trained, independent = payoffs[key], holdout[key]
        difference = trained['mean_bb'] - independent['mean_bb']
        standard_error = math.hypot(trained['se_bb'], independent['se_bb'])
        bound = _empirical_bernstein_radius(trained, delta) + _empirical_bernstein_radius(independent, delta)
        passed = abs(difference) <= bound
        qualified = (trained['samples'] >= PREFLOP_DEFAULTS['preflop_cache_min_samples']
                     and trained['se_bb'] <= PREFLOP_DEFAULTS['preflop_cache_max_se_bb'])
        rows.append(dict(key=key, difference_bb=difference, combined_standard_error_bb=standard_error,
            simultaneous_95_percent_difference_bound_bb=bound, passed=passed,
            qualified_for_live_cache=qualified,
            refinement_samples=trained['samples'], holdout_samples=independent['samples']))
        if not passed:
            failures.append(key)
    q = PREFLOP_DEFAULTS['preflop_cache_audit_fraction']
    # Analytic Bernoulli residual expectation, including an intentionally wrong
    # cached mean. This is the reason errors cannot turn into a fixed noisy game.
    target, arbitrary_cached_mean = 3.75, -101.
    identity = (1 - q) * arbitrary_cached_mean + q * (arbitrary_cached_mean + (target - arbitrary_cached_mean) / q)
    return dict(status='PASS' if not failures else 'FAIL', cells=rows, failures=failures,
        family_wise_error_bound=.05, independent_holdout=True,
        qualified_cache_cells=sum(row['qualified_for_live_cache'] for row in rows),
        total_cache_cells=len(rows), unbiased_residual_identity=abs(identity - target) <= 1e-12,
        residual_variance_identity='Var(X)/q + (1/q-1)*(E[X]-m)^2; an inaccurate m can increase variance',
        exact_key_coverage_warning='Only 256 exact-card/history/choice cells; live hit rate may be very low. Warm priors are the principal reusable preparation product.')


def _downstream_probe(game, blueprint, *, deadline):
    """Three prespecified paired postflop continuations, descriptive only."""
    from .combined_balanced_flop_search import CombinedBalancedFlopConfig, CombinedBalancedFlopPolicy
    from .modicum import BlueprintOracle
    from .preflop_rollouts import rollout_randomness, _draw_action
    from .preflop_validation import fixed_position
    from .balanced_flop_rollouts import get_worker_pool
    from .sweep_isolation_evaluate import default_configurations
    from .throughput_search_evaluate import decision_guard
    config = default_configurations(12)['balanced_flop']
    get_worker_pool(10, action_menu=game.action_menu, deadline=deadline,
                    feature_encoder_metadata=blueprint.feature_encoder.metadata())
    specs = (((48, 49, 0, 1), ('check_call', 'check_call')),
             ((44, 45, 4, 5), ('pot', 'check_call')),
             ((40, 41, 8, 9), ('pot', 'pot', 'check_call')))
    records = []
    for number, (holes, path) in enumerate(specs):
        _remaining(deadline, 75.)
        root = fixed_position(game, holes=holes)
        for action in path:
            root.apply_action(game.action_menu.index(action))
        if not root.is_chance_node():
            raise ValueError('Held-out downstream probe did not reach flop chance')
        deck, action_seeds = rollout_randomness(holes, seed=PREPARATION_SEED + 9000,
            nonce=number, sample=0, boundary=0, repetitions=2)[0]
        results, decisions = {}, {}
        for name in ('p368_continuation', 'actual_combined_balanced'):
            state, cards = root.clone(), iter(deck)
            rngs = [random.Random(seed) for seed in action_seeds]
            policies = [CombinedBalancedFlopPolicy(game, blueprint,
                CombinedBalancedFlopConfig(**dict(config, seed=PREPARATION_SEED + 10000 + number * 2 + seat)))
                for seat in range(2)] if name == 'actual_combined_balanced' else None
            oracle = BlueprintOracle(blueprint, 100000)
            count = 0
            try:
                for _ in range(game.max_game_length() + 16):
                    _remaining(deadline)
                    if state.is_terminal():
                        results[name] = float(state.returns()[0]) / 100.
                        decisions[name] = count
                        break
                    if state.is_chance_node():
                        state.apply_action(next(cards))
                        continue
                    view = state.decision_view()
                    if policies is not None:
                        _remaining(deadline, 75.)
                        started = time.monotonic()
                        with decision_guard(seconds=75.):
                            row = policies[view.actor].action_probabilities_from_view(
                                view, decision_deadline=started + 60.)
                    else:
                        row = oracle.many([view])[0]
                    state.apply_action(_draw_action(view, row, 0, rngs[view.actor]))
                    count += 1
                else:
                    raise RuntimeError('Held-out downstream continuation exceeded hand bound')
            finally:
                if policies is not None:
                    for policy in policies:
                        policy.close()
        records.append(dict(seed=PREPARATION_SEED + 9000, nonce=number,
            hole_cards=list(holes), preflop_path=list(path), results_bb=results,
            paired_difference_bb=results['actual_combined_balanced'] - results['p368_continuation'],
            decisions=decisions))
    return dict(status='COMPLETE', completed_pairs=len(records), records=records,
        decision_seconds=60., hard_decision_seconds=75.,
        mean_paired_difference_bb=float(np.mean([row['paired_difference_bb'] for row in records])),
        interpretation='Descriptive fixed-deal mismatch probe only: three pairs cannot establish fidelity or playing strength. Policies receive only the acting player DecisionView. This is not scored or used to select an algorithm.')


def _shutdown():
    from .preflop_rollouts import shutdown_worker_pools as preflop_shutdown
    from .balanced_flop_rollouts import shutdown_worker_pools as flop_shutdown
    preflop_stopped = preflop_shutdown() is True
    flop_stopped = flop_shutdown() is True
    return preflop_stopped and flop_stopped


def prepare(checkpoint, output, max_seconds=PREPARATION_MAX_SECONDS):
    """Create frozen artifacts under independently bounded 2h/1h/1h stages."""
    if not math.isfinite(max_seconds) or not 60. <= max_seconds <= PREPARATION_MAX_SECONDS:
        raise ValueError('Preparation budget must be between 60 seconds and four hours')
    output = Path(output)
    directory = output / 'preparation-artifact'
    if (directory / 'manifest.json').exists():
        raise FileExistsError('Refusing to overwrite an immutable preparation artifact')
    output.mkdir(parents=True, exist_ok=True)
    directory.mkdir(parents=True, exist_ok=True)
    started, checks, stages = time.monotonic(), {name: False for name in CHECKS}, {}
    deadline = started + max_seconds
    checkpoint_hash = digest(checkpoint)
    priors, payoffs, validation = {}, {}, {}
    report = dict(status='FAIL', admission_gate_passed=False, workers_stopped=False,
        artifact_directory=str(directory.resolve()), artifact_manifest_sha256=None,
        checkpoint_sha256=checkpoint_hash, preparation_revision=PREPARATION_REVISION,
        budget_seconds=max_seconds, resource_layout=dict(preparation_teams=1,
            native_threads=12, parallel_rollout_workers=10, scored_teams=2),
        scored_play_started=False, stages=stages)
    try:
        if checkpoint_hash != POLICY_SHA256:
            raise ValueError('Preparation checkpoint is not frozen P368')
        checks['checkpoint_identity'] = True
        game, blueprint = _load(checkpoint)
        usable = max_seconds - 30.  # stop/serialize reserve, outside all stages
        stage_caps = {name: usable * amount / PREPARATION_MAX_SECONDS for name, amount in (
            ('policy', PREPARATION_POLICY_SECONDS), ('cache', PREPARATION_CACHE_SECONDS),
            ('validation', PREPARATION_VALIDATION_SECONDS))}
        mark = time.monotonic()
        priors, descriptors, root_records = _prepare_priors(game, blueprint,
            deadline=min(deadline - 30., mark + stage_caps['policy']))
        stages['policy'] = dict(elapsed_seconds=time.monotonic() - mark,
            cap_seconds=stage_caps['policy'], roots=root_records)
        checks['all_root_learning_certificates'] = all(row['passed'] for row in root_records) and len(root_records) == 4
        certified = [row['certified_solution'] for row in priors.values() if 'certified_solution' in row]
        for solution in certified:
            validate_solution(solution)
        checks['certified_offline_solutions'] = len(certified) == 4
        stages['policy']['certified_root_count'] = len(certified)
        for descriptor in descriptors:
            _state_from_descriptor(game, descriptor)
        checks['cache_descriptors_valid'] = len(descriptors) == PREPARATION_CACHE_CELLS
        mark = time.monotonic()
        payoffs, metrics = _sample_cells(game, blueprint, descriptors, PREPARATION_CACHE_SAMPLES,
            seed=PREPARATION_SEED + 20000, deadline=min(deadline - 30., mark + stage_caps['cache']))
        stages['cache'] = dict(elapsed_seconds=time.monotonic() - mark, cap_seconds=stage_caps['cache'],
                               cells=len(payoffs), independent_samples_per_cell=PREPARATION_CACHE_SAMPLES,
                               batches=len(metrics))
        checks['refinement_sample_counts'] = (len(payoffs) == PREPARATION_CACHE_CELLS and
            all(row['samples'] == PREPARATION_CACHE_SAMPLES for row in payoffs.values()))
        mark = time.monotonic()
        validation_deadline = min(deadline - 30., mark + stage_caps['validation'])
        # Reserve half the validation stage for actual sixty-second downstream
        # decisions; accuracy validation may not consume this allocation.
        holdout, _ = _sample_cells(game, blueprint, descriptors, PREPARATION_HOLDOUT_SAMPLES,
            seed=PREPARATION_SEED + 30000,
            deadline=min(validation_deadline, mark + stage_caps['validation'] / 2))
        checks['holdout_sample_counts'] = (len(holdout) == PREPARATION_CACHE_CELLS and
            all(row['samples'] == PREPARATION_HOLDOUT_SAMPLES for row in holdout.values()))
        cache_assessment = _assess_holdout(payoffs, holdout)
        checks['holdout_statistical_checks'] = cache_assessment['status'] == 'PASS'
        checks['unbiased_cache_identity'] = cache_assessment['unbiased_residual_identity'] is True
        validation = dict(status='INCOMPLETE', cache=cache_assessment, holdout=holdout,
                          root_certificates=root_records, checks=checks)
        probe = _downstream_probe(game, blueprint, deadline=validation_deadline)
        checks['downstream_probe_complete'] = probe['status'] == 'COMPLETE' and probe['completed_pairs'] == 3
        validation.update(status='PASS', downstream_probe=probe)
        stages['validation'] = dict(elapsed_seconds=time.monotonic() - mark,
                                   cap_seconds=stage_caps['validation'])
        _remaining(deadline)
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        if hasattr(exc, 'preparation_records'):
            report['root_failure_records'] = exc.preparation_records
    finally:
        try:
            checks['workers_stopped'] = _shutdown()
        except Exception as exc:
            checks['workers_stopped'] = False
            report['shutdown_error'] = f'{type(exc).__name__}: {exc}'
    passed = all(checks.values()) and 'error' not in report and time.monotonic() < deadline
    validation.update(status='PASS' if passed else 'FAIL', checks=checks)
    for filename, value in (('priors.json', priors), ('payoffs.json', payoffs), ('validation.json', validation)):
        _write(directory / filename, value)
    manifest = dict(revision=REVISION, preparation_revision=PREPARATION_REVISION,
        status='PASS' if passed else 'FAIL', checkpoint_sha256=checkpoint_hash,
        policy_sha256=checkpoint_hash,
        files={name: digest(directory / name) for name in ('priors.json', 'payoffs.json', 'validation.json')},
        artifact_scope='Frozen priors and exact-card continuation estimates; no transferred live visits or regrets',
        decision_contract_seconds=60., preparation_seed=PREPARATION_SEED,
        resource_layout=report['resource_layout'])
    _write(directory / 'manifest.json', manifest)
    report['validation_summary'] = dict(
        certified_root_count=stages.get('policy', {}).get('certified_root_count', 0),
        cache_status=validation.get('cache', {}).get('status', 'INCOMPLETE'),
        qualified_cache_cells=validation.get('cache', {}).get('qualified_cache_cells', 0),
        total_cache_cells=validation.get('cache', {}).get('total_cache_cells', 0),
        holdout_failed_cells=len(validation.get('cache', {}).get('failures', [])),
        family_wise_error_bound=validation.get('cache', {}).get('family_wise_error_bound'),
        exact_key_coverage_warning=validation.get('cache', {}).get('exact_key_coverage_warning'),
        residual_variance_identity=validation.get('cache', {}).get('residual_variance_identity'),
        downstream_probe=validation.get('downstream_probe', dict(status='INCOMPLETE')))
    report.update(status=manifest['status'], admission_gate_passed=passed,
        workers_stopped=checks['workers_stopped'], checks=checks,
        artifact_manifest_sha256=digest(directory / 'manifest.json'),
        elapsed_seconds=time.monotonic() - started)
    _write(output / 'preparation_report.json', report)
    if passed:
        try:
            validate_artifact(directory, checkpoint_hash=checkpoint_hash,
                              expected_manifest_sha256=report['artifact_manifest_sha256'])
        except Exception as exc:
            # No structurally invalid artifact may retain an admission marker.
            validation['status'] = manifest['status'] = report['status'] = 'FAIL'
            report['admission_gate_passed'] = False
            report['error'] = f'Artifact validation failed: {type(exc).__name__}: {exc}'
            _write(directory / 'validation.json', validation)
            manifest['files']['validation.json'] = digest(directory / 'validation.json')
            _write(directory / 'manifest.json', manifest)
            report['artifact_manifest_sha256'] = digest(directory / 'manifest.json')
            _write(output / 'preparation_report.json', report)
    return report


def validate_artifact(directory, checkpoint_hash=None, expected_manifest_sha256=None):
    """Validate hashes, P368 identity and all offline admission evidence."""
    from .preflop_artifacts import artifact_manifest
    directory = Path(directory)
    if directory.is_symlink() or (directory / 'manifest.json').is_symlink():
        raise ValueError('Preparation artifacts may not use symlinks')
    if expected_manifest_sha256 is not None and digest(directory / 'manifest.json') != expected_manifest_sha256:
        raise ValueError('Preflop manifest digest changed')
    manifest = artifact_manifest(directory)
    expected = checkpoint_hash or POLICY_SHA256
    if expected != POLICY_SHA256 or manifest.get('checkpoint_sha256') != expected or manifest.get('policy_sha256') != expected:
        raise ValueError('Preparation artifact belongs to another checkpoint')
    validation = json.loads((directory / 'validation.json').read_text())
    if (validation.get('status') != 'PASS' or set(validation.get('checks', {})) != set(CHECKS)
            or any(validation['checks'][name] is not True for name in CHECKS)):
        raise ValueError('Preflop preparation admission checks did not pass')
    priors = json.loads((directory / 'priors.json').read_text())
    payoffs = json.loads((directory / 'payoffs.json').read_text())
    if not priors or len(payoffs) != PREPARATION_CACHE_CELLS:
        raise ValueError('Missing prepared priors or exact payoff cells')
    root_records = validation.get('root_certificates', [])
    root_keys = {public_key(row.get('public_history', [])) for row in root_records}
    certified_keys = {key for key, row in priors.items() if 'certified_solution' in row}
    if len(root_records) != 4 or len(root_keys) != 4 or certified_keys != root_keys:
        raise ValueError('Missing or misidentified certified offline root solutions')
    for key, row in priors.items():
        if 'certified_solution' in row:
            solution = validate_solution(row['certified_solution'])
            if solution['actions'] != row['actions']:
                raise ValueError('Certified root action set differs from its warm prior')
            cert = solution['certificate']
            for field in ('coverage_min', 'ess_min', 'tv_max'):
                if not math.isfinite(cert[field]):
                    raise ValueError('Nonfinite certified branch diagnostic')
            for branch in cert['branches']:
                for field in ('supported_mass', 'strategy_tv', 'weighted_ess', 'reach_probability'):
                    if not math.isfinite(branch[field]) or branch[field] < 0:
                        raise ValueError('Invalid certified branch diagnostic')
        values = np.asarray(row['strategy'], dtype=float)
        actions = row['actions']
        if (len(set(actions)) != len(actions) or values.shape != (169, len(actions))
                or not np.isfinite(values).all() or np.any(values < 0)
                or not np.allclose(values.sum(axis=1), 1., atol=1e-10, rtol=0)):
            raise ValueError('Invalid frozen preflop strategy prior')
    for key, row in payoffs.items():
        if (cell_key(row['descriptor']) != key or row['samples'] != PREPARATION_CACHE_SAMPLES
                or not math.isfinite(row['mean_bb']) or abs(row['mean_bb']) > 200.
                or not math.isfinite(row['se_bb']) or row['se_bb'] < 0):
            raise ValueError('Invalid frozen payoff estimate')
    return manifest
