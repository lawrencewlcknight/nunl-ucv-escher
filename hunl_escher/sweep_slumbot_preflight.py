"""Variant-specific four-way qualification with descriptive throughput reporting.

No provider calls, hand exclusions, policy tuning or speed-retention thresholds.
All fixtures use the unchanged historical betting tree and sweep-based mixture.
"""
from __future__ import annotations
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np

from .combined_affinity import allocate_cpu_sets, apply_cpu_set
from .combined_search_preflight import POSITIONS, PREFLIGHT_SEED
from .combined_search_evaluate import _process_peak_bytes, decision_guard
from .flop_search_preflight import _measure
from .river_sweep_preflight import fixed_position
from .search_evaluate import _write_json
from .sweep_slumbot_config import (WORKERS, SOLVER_THREADS, PREFLIGHT_MAX_SECONDS,
    REFERENCE_POSITION_RATES, search_configuration, verify_tested_sources, validate_variant)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _initialize(checkpoint, variant):
    import torch
    from .checkpointing import LoadedHUNLPolicy, load_checkpoint_payload
    from .game import load_hunl_game
    from .sweep_slumbot_policy import backend_module
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    payload = load_checkpoint_payload(checkpoint)
    game = load_hunl_game(payload['game']['action_menu'])
    backend_module(variant).warmup_compiled()
    return game, LoadedHUNLPolicy(game, checkpoint)


def _decision_record(game, blueprint, configuration, spec, *, worker_id, phase, variant, dcfr=None):
    from .combined_search import CombinedSearchConfig, CombinedSearchPolicy
    from .river_sweep_search import RiverSweepSearchConfig, RiverSweepSearchPolicy
    validate_variant(variant)
    policy_class = CombinedSearchPolicy if variant == 'combined' else RiverSweepSearchPolicy
    config_class = CombinedSearchConfig if variant == 'combined' else RiverSweepSearchConfig
    extra = {}
    if variant == 'range_dcfr':
        policy_class, extra = dcfr
        config_class = CombinedSearchConfig
    from .modicum import HAND_INDEX

    class RecordedPolicy(policy_class):
        def _make_range_search(self, street, *args, **kwargs):
            # Capture the exact inputs passed to the native game, without
            # pre-warming inference or reconstructing different posteriors.
            public, reach = args[1], args[2]
            self.measured_range_id = hashlib.sha256(
                np.asarray(reach, dtype='<f8').tobytes()).hexdigest()
            self.measured_public_root_id = _digest(dict(
                street=street, public_history=public._public_history,
                board=spec['board'][:street + 2],
                max_raises=kwargs['max_raises'], average_delay=kwargs['average_delay']))
            return super()._make_range_search(street, *args, **kwargs)

    state = fixed_position(game, spec)
    view = state.decision_view()
    policy = RecordedPolicy(game, blueprint, config_class(**configuration), **extra)
    try:
        if 'profile' in extra:
            from .range_v2_slumbot_policy import replay_early_streets
            replay_early_streets(policy, spec, view)
        # Use a separate uncached inference query as the observed blueprint row.
        prior = dict(blueprint.action_probabilities_from_view(view))
        started, cpu_started = time.monotonic(), time.process_time()
        with decision_guard():
            probabilities = policy.action_probabilities_from_view(view, decision_deadline=started + 60.)
        wall, cpu = time.monotonic() - started, time.process_time() - cpu_started
        if not probabilities or abs(sum(probabilities.values()) - 1.) > 1e-8:
            raise ValueError('Preflight policy is not normalized')
        for action, value in probabilities.items():
            if (not isinstance(action, (int, np.integer)) or isinstance(action, bool)
                    or not 0 <= action < len(view.legal_mask) or not view.legal_mask[action]
                    or not math.isfinite(value) or value < 0):
                raise ValueError('Preflight policy contains illegal or nonfinite action mass')
            if value:
                state.clone().apply_native_action(view.native_actions[action])
        index = HAND_INDEX[tuple(sorted(view.hole_cards))]
        committed = deepcopy(policy.last_rows)
        if committed is not None and set(committed[index]) != set(probabilities):
            raise ValueError('Committed all-hand strategy has different support')
        for action, value in probabilities.items():
            if committed is not None and abs(committed[index][action] - value) > 1e-10:
                raise ValueError('Played row differs from committed strategy')
            assigned = policy.beliefs.likelihood(view, view.native_actions[action])[index]
            if abs(float(assigned) - value) > 1e-10:
                raise ValueError('Range likelihood differs from deployed policy')
        if policy.last_rows != committed:
            raise ValueError('Querying action likelihood changed the committed strategy')
        diagnostic = policy.diagnostics()
        applied = diagnostic.get('searched_decisions', 0) == 1
        if applied and 'profile' in extra:
            # One opponent action per completed round on the fixed check/call path.
            updates = [v.street for v, *_ in policy.beliefs.updates]
            if updates != list(range(view.street)):
                raise ValueError('Unexpected v2 opponent updates on the qualification path')
        mixture = (policy.last_turn_deployed_mixture if view.street == 2
                   else diagnostic.get('late_mixture_sum', 0.) if applied else 0.)
        fallback_verified = (not applied and all(abs(probabilities.get(a, 0.) - prior.get(a, 0.)) < 1e-7
                             for a in set(probabilities) | set(prior)))
        if not applied and not fallback_verified:
            raise ValueError('Rejected search did not return the frozen P368 fallback')
        return dict(position=spec['name'], street=spec['street'], worker_id=worker_id,
            phase=phase, variant=variant, threads=configuration['solver_threads'],
            wall_seconds=wall, cpu_seconds=cpu, effective_cores=cpu / wall,
            diagnostics=diagnostic, solver_diagnostics=deepcopy(policy.last_solve_diagnostics),
            probabilities=probabilities, frozen_blueprint_probabilities=prior,
            deployed_search_mixture=mixture, immutable_actual_commit_verified=True,
            search_applied=applied, blueprint_fallback_verified=fallback_verified,
            all_hand_commit_available=committed is not None,
            public_root_sha256=getattr(policy, 'measured_public_root_id', None),
            range_sha256=getattr(policy, 'measured_range_id', None),
            position_sha256=_digest(asdict(view)), process_peak_rss_bytes=_process_peak_bytes())
    finally:
        policy.close()


def _position_worker(checkpoint, configurations, specs, cpus, worker_id, phase,
                     barrier, messages, deadline):
    try:
        variant, = configurations
        validate_variant(variant)
        apply_cpu_set(cpus)
        game, blueprint = _initialize(checkpoint, variant)
        dcfr = None
        if variant == 'range_dcfr':
            from .sweep_slumbot_policy import dcfr_inputs
            dcfr = dcfr_inputs(game, checkpoint)
        barrier.wait(timeout=max(.01, min(120., deadline - time.monotonic())))
        for spec in specs:
            if time.monotonic() + 75 >= deadline:
                raise TimeoutError('Insufficient preflight budget for a guarded decision')
            messages.put((worker_id, 'active', dict(position=spec['name'], hard_deadline=time.monotonic() + 75.)))
            record = _decision_record(game, blueprint, configurations[variant], spec,
                worker_id=worker_id, phase=phase, variant=variant, dcfr=dcfr)
            record['cpu_affinity'] = list(cpus)
            messages.put((worker_id, 'record', record))
            barrier.wait(timeout=max(.01, min(120., deadline - time.monotonic())))
        messages.put((worker_id, 'done', None))
    except BaseException as exc:
        messages.put((worker_id, 'error', f'{type(exc).__name__}: {exc}'))


def assess_measurement(measurement, cpu_sets, *, variant):
    validate_variant(variant)
    failures, comparisons = [], {}
    records = measurement.get('records', [])
    if measurement.get('workers_stopped') is not True or measurement.get('error'):
        failures.append('Measurement failed or worker shutdown was not verified')
    if measurement.get('workers') != WORKERS or measurement.get('threads') != SOLVER_THREADS:
        failures.append('Wrong qualification layout')
    expected = {(worker,spec['name']) for worker in range(WORKERS) for spec in POSITIONS}
    actual = [(r.get('worker_id'), r.get('position')) for r in records]
    if set(actual) != expected or len(actual) != len(expected):
        failures.append('Incomplete or duplicate qualification cases')
    if (len(cpu_sets) != WORKERS or any(len(g) != SOLVER_THREADS or len(set(g)) != SOLVER_THREADS for g in cpu_sets)
            or len(set(c for g in cpu_sets for c in g)) != WORKERS * SOLVER_THREADS):
        failures.append('CPU allocations overlap or have incorrect size')
    specs = {s['name']: s for s in POSITIONS}
    for row in records:
        name, worker = str(row.get('position')), row.get('worker_id')
        spec = specs.get(name)
        if (spec is None or type(worker) is not int or not 0 <= worker < WORKERS
                or row.get('variant') != variant or row.get('street') != spec['street']
                or row.get('threads') != SOLVER_THREADS):
            failures.append(name + ': wrong variant, position or worker identity')
            continue
        if len(cpu_sets) != WORKERS or row.get('cpu_affinity') != cpu_sets[worker]:
            failures.append(name + ': affinity differs from reserved CPUs')
        wall, cpu = row.get('wall_seconds', math.nan), row.get('cpu_seconds', math.nan)
        if not math.isfinite(wall) or not 0 < wall <= 60.25 or not math.isfinite(cpu) or cpu < 0:
            failures.append(name + ': invalid decision timing')
        if row.get('immutable_actual_commit_verified') is not True:
            failures.append(name + ': immutable action commitment unverified')
        diagnostic, solver = row.get('diagnostics', {}), row.get('solver_diagnostics', {})
        applied = diagnostic.get('searched_decisions', 0) == 1
        rounds, mixture = diagnostic.get('late_completed_iterations', 0), row.get('deployed_search_mixture', math.nan)
        if (not math.isfinite(rounds) or rounds < 0 or not math.isfinite(mixture)
                or not 0 <= mixture <= 1):
            failures.append(name + ': invalid work count or mixture')
        elif abs(mixture - (rounds/(rounds+64.) if applied else 0.)) > 1e-10:
            failures.append(name + ': original completed-round mixture changed')
        if not applied and row.get('blueprint_fallback_verified') is not True:
            failures.append(name + ': unsupported output is not a verified P368 fallback')
        if any(diagnostic.get(k,0) for k in ('stop_finalization_time_limit',
                'late_stop_nonfinite_update','late_rejected_nonfinite')):
            failures.append(name + ': numerical or finalization defect')
        if solver:
            peak = solver.get('native_peak_active_workers')
            if type(peak) is not int or not 0 <= peak <= SOLVER_THREADS or solver.get('threads_per_decision') != SOLVER_THREADS:
                failures.append(name + ': native CPU allocation exceeds or differs from configuration')
            expected_backend = ('cpp17_combined_resident_full48' if variant in ('combined', 'range_dcfr') else
                'cpp17_coordinated_full48river' if spec['street'] == 2 else 'cpp17_parallel_full_range')
            if solver.get('compiled_backend') != expected_backend:
                failures.append(name + ': wrong historical native backend')
        elif applied or rounds:
            failures.append(name + ': missing native solver diagnostics')
        if spec['street'] == 2 and solver:
            if variant == 'range_dcfr' and solver.get('solver') != 'full48_dcfr_1.5_0_2':
                failures.append(name + ': expected the discounted turn solver')
            sweeps, counts = solver.get('completed_full_sweeps',0), solver.get('turn_board_counts',{})
            cards = {str(c) for c in range(52) if c not in spec['board'][:4]}
            if (type(sweeps) is not int or sweeps < 0 or sweeps != rounds
                    or (applied and sweeps < 64) or {str(c) for c in counts} != cards
                    or any(type(v) is not int or v != sweeps for v in counts.values())
                    or solver.get('turn_distinct_boards') != (48 if sweeps else 0)
                    or solver.get('completed_card_evaluations') != 48*sweeps
                    or solver.get('completed_seat_evaluations') != 96*sweeps):
                failures.append(name + ': incomplete or unsupported full-river sweep accounting')
    if variant == 'range_dcfr':
        for worker in range(WORKERS):
            if not any(r.get('worker_id') == worker and r.get('street') == 2
                       and r.get('search_applied') for r in records):
                failures.append(f'Worker {worker} did not apply discounted turn search')
    for name, reference in REFERENCE_POSITION_RATES.items():
        rows = [r for r in records if r.get('position') == name]
        rates = [r.get('diagnostics',{}).get('late_completed_iterations',0)/max(r.get('wall_seconds',0),1e-9) for r in rows]
        measured = statistics.mean(rates) if rates else 0.
        comparisons[name] = dict(reference_combined_updates_per_second=reference,
            measured_updates_per_second=measured, retention=measured/reference,
            worker_rates=rates, supported_search_count=sum(r.get('diagnostics',{}).get('searched_decisions',0)==1 for r in rows),
            effective_cores=[r.get('cpu_seconds',0)/max(r.get('wall_seconds',0),1e-9) for r in rows])
    return dict(status='FAIL' if failures else 'PASS', variant=variant,
        admission_gate_passed=not failures, failures=failures, resource_comparisons=comparisons,
        throughput_gate_enabled=False, reference_rate_comparison='diagnostic_only')


def run_preflight(checkpoint, output, *, variant, max_seconds=PREFLIGHT_MAX_SECONDS):
    validate_variant(variant)
    if not math.isfinite(max_seconds) or not 10 < max_seconds <= PREFLIGHT_MAX_SECONDS:
        raise ValueError('Preflight requires a bounded setup budget above 10 seconds')
    from .checkpointing import sha256_file
    started = time.monotonic()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output/'preflight.json'
    if target.exists():
        raise FileExistsError('Qualification exists; no automatic retry')
    report = dict(status='FAIL', variant=variant, admission_gate_passed=False, workers_stopped=True,
        checkpoint_sha256=sha256_file(checkpoint), positions=list(POSITIONS),
        workers=WORKERS, threads=SOLVER_THREADS, max_seconds=max_seconds,
        preflight_search_seed=PREFLIGHT_SEED,
        score_dependent_gate=False, fixed_positions_are_not_pilot_hands=True,
        throughput_gate_enabled=False, reference_rate_comparison='diagnostic_only',
        interpretation='Four simultaneous decisions use the original policy and per-decision settings. Legal policy, immutable commitments, native identity, complete-update accounting, timing and CPU allocation are required. Throughput and correctly committed P368 fallback coverage are diagnostic and cannot alter the live policy or sample.')
    try:
        report['source_verification'] = verify_tested_sources(variant)
        cpu_sets = allocate_cpu_sets(WORKERS,SOLVER_THREADS)
        report['cpu_sets'] = cpu_sets
        configuration = search_configuration(variant)
        report['search_configuration'] = configuration
        report['production_search_seed'] = configuration['seed']
        # The shared measurement helper substitutes a deterministic fixture
        # seed; retain both settings explicitly without changing live play.
        report['preflight_search_configuration'] = dict(configuration, seed=PREFLIGHT_SEED)
        measurement = _measure(checkpoint,{variant:configuration},threads=SOLVER_THREADS,workers=WORKERS,
            phase='concurrent4x12',cpus=[c for group in cpu_sets for c in group],
            deadline=started+max_seconds-10.,specs=POSITIONS,worker_target=_position_worker,seed=PREFLIGHT_SEED)
        report['measurement'] = measurement
        report['workers_stopped'] = measurement.get('workers_stopped') is True
        report.update(assess_measurement(measurement,cpu_sets,variant=variant))
    except BaseException as exc:
        report.update(status='FAIL',admission_gate_passed=False,error=f'{type(exc).__name__}: {exc}')
    finally:
        report['elapsed_seconds'] = time.monotonic()-started
        _write_json(target,report)
    return report
