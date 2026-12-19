"""Counterbalanced 12-vs-16-vCPU engineering measurements before Slumbot.

Three identical fixed turn positions are measured in simultaneous, disjoint
worker groups. The order is 12/16 then 16/12; each process starts with fresh
beliefs and inference caches. Speed and 12-thread support are descriptive, never admission gates or
layout-selection rules; supported production 16-thread output is required. A final river fixture qualifies production 3x16 use.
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
from .combined_search_preflight import POSITIONS as FIXTURES, PREFLIGHT_SEED
from .combined_search_evaluate import _process_peak_bytes, decision_guard
from .flop_search_preflight import _measure
from .river_sweep_preflight import fixed_position
from .search_evaluate import _write_json
from .card_parallel_slumbot_config import (WORKERS, SOLVER_THREADS, CARD_WORKERS,
    PREFLIGHT_MAX_SECONDS, search_configuration, verify_tested_sources)

TURN_POSITIONS = tuple(spec for spec in FIXTURES if spec['street'] == 2)
RIVER_POSITION = next(spec for spec in FIXTURES if spec['street'] == 3)
PHASES = (('round0_12', 12), ('round0_16', 16), ('round1_16', 16), ('round1_12', 12))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _initialize(checkpoint):
    import torch
    from .checkpointing import LoadedHUNLPolicy, load_checkpoint_payload
    from .game import load_hunl_game
    from .card_parallel_range_search import warmup_compiled
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    payload = load_checkpoint_payload(checkpoint)
    game = load_hunl_game(payload['game']['action_menu'])
    warmup_compiled()
    return game, LoadedHUNLPolicy(game, checkpoint)


def _decision_record(game, blueprint, configuration, spec, *, worker_id, phase):
    from .card_parallel_search import CardParallelSearchConfig, CardParallelSearchPolicy
    from .modicum import HAND_INDEX

    class RecordedPolicy(CardParallelSearchPolicy):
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
    policy = RecordedPolicy(game, blueprint, CardParallelSearchConfig(**configuration))
    # Use a separate uncached inference query as the observed blueprint row.
    prior = dict(blueprint.action_probabilities_from_view(view))
    started, cpu_started = time.monotonic(), time.process_time()
    try:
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
        mixture = (policy.last_turn_deployed_mixture if view.street == 2
                   else diagnostic.get('late_mixture_sum', 0.) if applied else 0.)
        fallback_verified = (not applied and all(abs(probabilities.get(a, 0.) - prior.get(a, 0.)) < 1e-7
                             for a in set(probabilities) | set(prior)))
        if not applied and not fallback_verified:
            raise ValueError('Rejected search did not return the frozen P368 fallback')
        return dict(position=spec['name'], street=spec['street'], worker_id=worker_id,
            phase=phase, threads=configuration['solver_threads'], card_workers=configuration['card_workers'],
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
        apply_cpu_set(cpus)
        game, blueprint = _initialize(checkpoint)
        spec = specs[worker_id] if len(specs) == WORKERS else specs[0]
        barrier.wait(timeout=max(.01, min(120., deadline - time.monotonic())))
        if time.monotonic() + 75 >= deadline:
            raise TimeoutError('Insufficient preflight budget for a guarded decision')
        messages.put((worker_id, 'active', dict(position=spec['name'], hard_deadline=time.monotonic() + 75.)))
        record = _decision_record(game, blueprint, configurations['card_parallel'], spec,
                                  worker_id=worker_id, phase=phase)
        record['cpu_affinity'] = list(cpus)
        messages.put((worker_id, 'record', record))
        messages.put((worker_id, 'done', None))
    except BaseException as exc:
        messages.put((worker_id, 'error', f'{type(exc).__name__}: {exc}'))


def assess_measurements(measurements, allocations):
    """Fail only correctness/support/deadlines, never comparative throughput."""
    failures = []
    expected_phases = dict((*PHASES, ('river16', 16)))
    by_phase = {m.get('phase'): m for m in measurements}
    if set(by_phase) != set(expected_phases) or len(measurements) != len(expected_phases):
        failures.append('Incomplete or duplicate measurement phases')
    by_identity = {}
    for phase, threads in expected_phases.items():
        measurement = by_phase.get(phase, {})
        if (measurement.get('error') or measurement.get('workers_stopped') is not True
                or measurement.get('workers') != WORKERS or measurement.get('threads') != threads):
            failures.append(phase + ': measurement failed, wrong layout or shutdown unverified')
        rows = measurement.get('records', [])
        specs = (RIVER_POSITION,) * WORKERS if phase == 'river16' else TURN_POSITIONS
        expected = {(worker, spec['name']) for worker, spec in enumerate(specs)}
        actual = [(r.get('worker_id'), r.get('position')) for r in rows]
        if set(actual) != expected or len(actual) != len(expected):
            failures.append(phase + ': missing or duplicate fixed-position records')
        cpus = allocations.get(threads, [])
        if (len(cpus) != WORKERS or any(len(g) != threads or len(set(g)) != threads for g in cpus)
                or len(set(c for g in cpus for c in g)) != WORKERS * threads):
            failures.append(phase + ': CPU groups overlap or have incorrect size')
        for row in rows:
            worker = row.get('worker_id')
            if type(worker) is not int or not 0 <= worker < WORKERS:
                failures.append(phase + ': invalid worker identity')
                continue
            spec = specs[worker]
            name = phase + '/' + spec['name']
            if (row.get('position') != spec['name'] or row.get('street') != spec['street']
                    or row.get('threads') != threads or row.get('card_workers') != CARD_WORKERS
                    or len(cpus) != WORKERS or row.get('cpu_affinity') != cpus[worker]):
                failures.append(name + ': position/configuration/affinity mismatch')
            wall, cpu = row.get('wall_seconds', math.nan), row.get('cpu_seconds', math.nan)
            if (not math.isfinite(wall) or not 0 < wall <= 60.25
                    or not math.isfinite(cpu) or cpu < 0):
                failures.append(name + ': invalid or over-budget timing')
            if row.get('immutable_actual_commit_verified') is not True:
                failures.append(name + ': action commitment unverified')
            diagnostics, solver = row.get('diagnostics', {}), row.get('solver_diagnostics', {})
            applied = diagnostics.get('searched_decisions', 0) == 1
            production = threads == SOLVER_THREADS
            expected_mix = (.875 if spec['street'] == 2 else 1.) if applied else 0.
            mix = row.get('deployed_search_mixture', math.nan)
            if not math.isfinite(mix) or abs(mix - expected_mix) > 1e-10:
                failures.append(name + ': deployment mixture is not the fixed study value')
            rounds = diagnostics.get('late_completed_iterations', 0)
            if (diagnostics.get('searched_decisions', 0) not in (0, 1)
                    or not math.isfinite(rounds) or rounds < 0
                    or (production and (not applied or rounds <= 0))):
                failures.append(name + ': invalid work count or unsupported production search')
            if not applied and row.get('blueprint_fallback_verified') is not True:
                failures.append(name + ': unsupported output is not verified P368 fallback')
            if solver:
                peak = solver.get('native_peak_active_workers')
                contexts = solver.get('native_card_contexts')
                capacity = solver.get('native_parallel_card_capacity')
                expected_contexts = CARD_WORKERS if spec['street'] == 2 else 0
                if (type(peak) is not int or not 0 <= peak <= threads
                        or solver.get('native_total_worker_limit') != threads
                        or solver.get('native_nested_worker_pools') is not False
                        or contexts != expected_contexts or type(capacity) is not int
                        or not 0 <= capacity <= expected_contexts
                        or (applied and capacity != expected_contexts)
                        or solver.get('card_workers') != (CARD_WORKERS if spec['street'] == 2 else 1)):
                    failures.append(name + ': invalid or oversubscribed native resource accounting')
            elif production or applied or rounds:
                failures.append(name + ': missing native solver diagnostics')
            if any(diagnostics.get(k, 0) for k in ('stop_finalization_time_limit',
                    'late_stop_nonfinite_update', 'late_rejected_nonfinite')):
                failures.append(name + ': numerical/finalization failure')
            for key in ('public_root_sha256', 'range_sha256', 'position_sha256'):
                value = row.get(key)
                #12-thread preprocessing may validly return the blueprint
                #before native construction. Such a case has no range-speed
                #comparison; it cannot select or change the16-thread layout.
                if key != 'position_sha256' and value is None and not solver and not production and not applied:
                    continue
                if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
                    failures.append(name + ': invalid input identity ' + key)
            by_identity[(phase, worker)] = row
            if spec['street'] == 2 and solver:
                sweeps, counts = solver.get('completed_full_sweeps', 0), solver.get('turn_board_counts', {})
                cards = {str(c) for c in range(52) if c not in spec['board'][:4]}
                if (type(sweeps) is not int or sweeps < 0 or sweeps != rounds
                        or ((production or applied) and sweeps < 64)
                        or {str(c) for c in counts} != cards
                        or any(type(v) is not int or v != sweeps for v in counts.values())
                        or solver.get('turn_distinct_boards') != (48 if sweeps else 0)
                        or solver.get('completed_card_evaluations') != 48 * sweeps
                        or solver.get('completed_seat_evaluations') != 96 * sweeps):
                    failures.append(name + ': insufficient or incomplete full-river sweep accounting')
    comparisons = []
    for worker, spec in enumerate(TURN_POSITIONS):
        paired = []
        for round_id in (0, 1):
            a, b = (by_identity.get((f'round{round_id}_{threads}', worker)) for threads in (12, 16))
            if a is None or b is None:
                continue
            identity_keys = ('public_root_sha256', 'range_sha256', 'position_sha256')
            comparable = all(a.get(k) is not None and b.get(k) is not None for k in identity_keys)
            if any(a.get(k) is not None and b.get(k) is not None and a[k] != b[k] for k in identity_keys):
                failures.append(spec['name'] + ': 12/16 measurements used different inputs')
            reference = by_identity.get(('round0_16', worker))
            if reference and any(r.get(k) is not None and reference.get(k) is not None and r[k] != reference[k]
                                 for r in (a, b) for k in identity_keys):
                failures.append(spec['name'] + ': repeated measurements changed fixed inputs')
            rates = {str(t): r.get('solver_diagnostics', {}).get('completed_full_sweeps', 0) /
                     max(r.get('wall_seconds', 0), 1e-9) for t, r in ((12, a), (16, b))}
            paired.append(dict(round=round_id, order=[12, 16] if round_id == 0 else [16, 12],
                sweeps_per_decision_second=rates, same_native_inputs_verified=comparable,
                twelve_thread_search_applied=a.get('diagnostics', {}).get('searched_decisions', 0) == 1,
                sixteen_over_twelve=rates['16'] / rates['12'] if rates['12'] and comparable else None))
        ratios = [r['sixteen_over_twelve'] for r in paired if r['sixteen_over_twelve'] is not None]
        comparisons.append(dict(position=spec['name'], worker_id=worker, rounds=paired,
            mean_sixteen_over_twelve=statistics.mean(ratios) if ratios else None))
    return dict(status='FAIL' if failures else 'PASS', admission_gate_passed=not failures,
        failures=failures, resource_comparisons=comparisons, throughput_gate_enabled=False,
        layout_selection_enabled=False, production_layout=dict(workers=WORKERS, threads=SOLVER_THREADS))


def run_preflight(checkpoint, output, *, max_seconds=PREFLIGHT_MAX_SECONDS):
    if not math.isfinite(max_seconds) or not 10 < max_seconds <= PREFLIGHT_MAX_SECONDS:
        raise ValueError('Preflight needs more than 10s and at most the configured setup limit')
    from .checkpointing import sha256_file
    started = time.monotonic()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / 'preflight.json'
    if target.exists():
        raise FileExistsError('Qualification exists; no automatic retry')
    report = dict(status='FAIL', admission_gate_passed=False, workers_stopped=True,
        checkpoint_sha256=sha256_file(checkpoint), positions=list(TURN_POSITIONS),
        river_position=RIVER_POSITION, measurements=[], workers=WORKERS, threads=SOLVER_THREADS,
        card_workers=CARD_WORKERS, throughput_gate_enabled=False, layout_selection_enabled=False,
        max_seconds=max_seconds, decision_seconds=60., preflight_seed=PREFLIGHT_SEED,
        score_dependent_gate=False,
        fixed_positions_are_not_pilot_hands=True,
        interpretation='AB/BA engineering measurements on three fixed turn positions with fresh processes/caches and identical inferred ranges. Three decisions are concurrent in every phase; 3x12 uses 36 vCPUs and 3x16 uses 48. Speed and 12-thread support are diagnostic only; valid P368 fallback is permitted in the 12-thread measurements. Supported 16-thread production output is required. This is not a playing-strength or whole-machine-efficiency guarantee. The prespecified live layout is 3x16; all 4000 provider hands count.')
    try:
        report['source_verification'] = verify_tested_sources()
        full = allocate_cpu_sets(WORKERS, SOLVER_THREADS)
        # Each 12-vCPU group is made from whole physical cores within its
        # corresponding16-vCPU reservation, never adjacent CPU-number slices.
        allocations = {16: full, 12: [allocate_cpu_sets(1, 12, available=group)[0] for group in full]}
        report['cpu_sets'] = full
        report['cpu_allocations'] = {str(k): v for k, v in allocations.items()}
        for phase, threads in (*PHASES, ('river16', 16)):
            measurement = _measure(checkpoint, {'card_parallel': search_configuration(threads=threads)},
                threads=threads, workers=WORKERS, phase=phase,
                cpus=[c for group in allocations[threads] for c in group],
                deadline=started + max_seconds - 10.,
                specs=(RIVER_POSITION,) if phase == 'river16' else TURN_POSITIONS,
                worker_target=_position_worker, seed=PREFLIGHT_SEED)
            report['measurements'].append(measurement)
            report['workers_stopped'] &= measurement.get('workers_stopped') is True
            _write_json(target, report)
            if measurement.get('error') or not report['workers_stopped']:
                raise RuntimeError(measurement.get('error') or 'Measurement worker shutdown unverified')
        report.update(assess_measurements(report['measurements'], allocations))
    except BaseException as exc:
        report.update(status='FAIL', admission_gate_passed=False, error=f'{type(exc).__name__}: {exc}')
    finally:
        report['elapsed_seconds'] = time.monotonic() - started
        _write_json(target, report)
    return report
