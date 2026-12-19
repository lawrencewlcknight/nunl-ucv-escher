"""Bounded, score-independent qualification of the isolated turn-weight study."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from .card_parallel_weight_search import ARMS, CardParallelWeightConfig, CardParallelWeightPolicy
from .card_parallel_slumbot_preflight import _initialize
from .combined_affinity import allocate_cpu_sets, apply_cpu_set
from .combined_search_preflight import POSITIONS
from .combined_search_evaluate import _process_peak_bytes, decision_guard
from .flop_search_preflight import _measure
from .river_sweep_preflight import fixed_position
from .search_evaluate import _write_json

WORKERS, THREADS, CARD_WORKERS = 3, 16, 4
PREFLIGHT_SEED = 2026123001
MAX_PREFLIGHT_SECONDS = 2700.
FIXED_WORK_ROUNDS = {2: 64, 3: 512}
EARLY_POSITIONS = tuple(dict(POSITIONS[0], name=name, street=street)
                        for name, street in (('preflop', 0), ('flop', 1)))
PHASES = ('fixed_work', 'production')


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _array_digest(value):
    return hashlib.sha256(np.asarray(value, dtype='<f8').tobytes()).hexdigest()


def verify_mixture_algebra():
    """All 1,326 rows, omitted bets and river parity, independent of native work."""
    from .modicum import HANDS
    rows = {i: {0: .2, 1: .3, 2: .5} for i in range(len(HANDS))}
    solver = SimpleNamespace(street=2, actions=(0, 1),
                             root_policy=lambda: np.tile((.25, .75), (len(HANDS), 1)))
    checked = 0
    for arm in ARMS:
        policy = object.__new__(CardParallelWeightPolicy)
        policy.config = CardParallelWeightConfig(turn_weighting=arm)
        for street in (2, 3):
            solver.street = street
            for rounds in (64, 128, 512):
                mixed, weight = policy._mixed_root_rows(solver, rows, rounds)
                expected = (rounds / (rounds + 64.) if arm == 'sweep_dependent' else .875) if street == 2 else 1.
                if weight != expected or set(mixed) != set(rows):
                    raise AssertionError('Incorrect all-hand weighting or hand support')
                for index, prior in rows.items():
                    target = {0: (1-expected)*prior[0] + expected*.25,
                              1: (1-expected)*prior[1] + expected*.75,
                              2: (1-expected)*prior[2]}
                    if set(mixed[index]) != set(prior):
                        raise AssertionError('A search-omitted blueprint action disappeared')
                    np.testing.assert_allclose(list(mixed[index].values()), list(target.values()), atol=1e-12)
                checked += len(rows)
    return dict(status='VERIFIED', all_hand_rows_checked=checked,
                omitted_actions_verified=True, river_parity_verified=True,
                fixed_sweeps=[64, 128, 512])


def _backend_worker(checkpoint, configurations, specs, cpus, worker_id, phase,
                    barrier, messages, deadline):
    try:
        apply_cpu_set(cpus)
        from . import card_parallel_range_search as backend
        metadata = backend.warmup_compiled()
        verification = backend.verify_backend()
        messages.put((worker_id, 'record', dict(metadata=metadata,
            verification=verification, mixture_algebra=verify_mixture_algebra())))
        messages.put((worker_id, 'done', None))
    except BaseException as exc:
        messages.put((worker_id, 'error', f'{type(exc).__name__}: {exc}'))


def _decision_record(game, blueprint, configuration, spec, *, worker_id, phase, arm):
    from .modicum import HAND_INDEX

    class RecordedPolicy(CardParallelWeightPolicy):
        def _make_range_search(self, street, *args, **kwargs):
            public, reach = args[1], args[2]
            self.range_id = _array_digest(reach)
            self.root_id = _digest(dict(street=street, history=public._public_history,
                board=spec['board'][:street+2],
                options={k: v for k, v in kwargs.items() if k not in ('deadline', 'shared_cache')}))
            return super()._make_range_search(street, *args, **kwargs)

        def _advance_range_search(self, solver, view, priors, deadline):
            self.prior_id = _digest([(int(i), [(int(a), float(p)) for a, p in sorted(row.items())])
                                    for i, row in sorted(priors.items())])
            count = FIXED_WORK_ROUNDS[view.street] if phase == 'fixed_work' else self.config.late_iterations
            stats = solver.advance(count, deadline=deadline)
            if phase == 'fixed_work':
                self.learned_id = _array_digest(solver.root_policy())
            return stats

        def _mixed_root_rows(self, solver, priors, iterations):
            rows, weight = super()._mixed_root_rows(solver, priors, iterations)
            # Independently check every board-compatible hand on the full menu.
            learned, actions = solver.root_policy(), solver.actions
            if set(rows) != set(priors):
                raise AssertionError('All-hand mixture lost private hands')
            for index, prior in priors.items():
                if set(rows[index]) != set(prior):
                    raise AssertionError('All-hand mixture lost blueprint actions')
                expected = {a: (1-weight)*p + weight*(float(learned[index, actions.index(a)])
                            if a in actions else 0.) for a, p in prior.items()}
                total = sum(expected.values())
                for action, probability in rows[index].items():
                    if not math.isfinite(probability) or abs(probability-expected[action]/total) > 1e-10:
                        raise AssertionError('All-hand mixture differs from declared formula')
            self.full_rows_verified = True
            return rows, weight

    state = fixed_position(game, spec)
    view = state.decision_view()
    policy = RecordedPolicy(game, blueprint, CardParallelWeightConfig(**configuration))
    prior = dict(blueprint.action_probabilities_from_view(view))
    started, cpu_started = time.monotonic(), time.process_time()
    try:
        with decision_guard():
            probabilities = policy.action_probabilities_from_view(view, decision_deadline=started+60.)
        wall, cpu = time.monotonic()-started, time.process_time()-cpu_started
        if not probabilities or abs(sum(probabilities.values())-1.) > 1e-8:
            raise ValueError('Preflight policy is not normalized')
        committed = deepcopy(policy.last_rows)
        index = HAND_INDEX[tuple(sorted(view.hole_cards))]
        for action, value in probabilities.items():
            if (not isinstance(action, (int, np.integer)) or isinstance(action, bool)
                    or not 0 <= action < len(view.legal_mask) or not view.legal_mask[action]
                    or not math.isfinite(value) or value < 0):
                raise ValueError('Illegal or nonfinite action probability')
            if value:
                state.clone().apply_native_action(view.native_actions[action])
            likelihood = policy.beliefs.likelihood(view, view.native_actions[action])
            if abs(float(likelihood[index])-value) > 1e-10:
                raise ValueError('Actual policy differs from its immutable commitment')
            if committed is not None:
                for hand, row in committed.items():
                    if abs(float(likelihood[hand])-row.get(action, 0.)) > 1e-10:
                        raise ValueError('All-hand action likelihood differs from deployed rows')
        if committed is not None and committed[index] != probabilities:
            raise ValueError('Actual row differs from all-hand commitment')
        if policy.last_rows != committed:
            raise ValueError('Likelihood observation mutated committed rows')
        diagnostic = policy.diagnostics()
        applied = diagnostic.get(f'street_{view.street}_searched', 0) == 1
        fallback = (not applied and all(abs(probabilities.get(a, 0.)-prior.get(a, 0.)) < 1e-7
                                       for a in set(probabilities) | set(prior)))
        if not applied and not fallback:
            raise ValueError('Rejected search did not preserve frozen P368')
        return dict(position=spec['name'], street=spec['street'], worker_id=worker_id,
            phase=phase, arm=arm, threads=THREADS, card_workers=CARD_WORKERS,
            wall_seconds=wall, cpu_seconds=cpu, effective_cores=cpu/wall,
            diagnostics=diagnostic, solver_diagnostics=deepcopy(policy.last_solve_diagnostics),
            probabilities=probabilities, frozen_blueprint_probabilities=prior,
            deployed_search_mixture=policy.last_deployed_search_mixture,
            immutable_actual_commit_verified=True, all_hand_commit_available=committed is not None,
            full_hand_mixture_verified=getattr(policy, 'full_rows_verified', False),
            search_applied=applied, blueprint_fallback_verified=fallback,
            public_root_sha256=getattr(policy, 'root_id', None),
            range_sha256=getattr(policy, 'range_id', None),
            blueprint_rows_sha256=getattr(policy, 'prior_id', None),
            learned_rows_sha256=getattr(policy, 'learned_id', None),
            position_sha256=_digest(asdict(view)), process_peak_rss_bytes=_process_peak_bytes())
    finally:
        policy.close()


def _position_worker(checkpoint, configurations, specs, cpus, worker_id, phase,
                     barrier, messages, deadline):
    try:
        apply_cpu_set(cpus)
        game, blueprint = _initialize(checkpoint)
        barrier.wait(timeout=max(.01, min(120., deadline-time.monotonic())))
        for spec in specs:
            for arm in ARMS:
                if time.monotonic()+75 >= deadline:
                    raise TimeoutError('Insufficient preflight budget for a guarded decision')
                messages.put((worker_id, 'active', dict(position=spec['name'], arm=arm,
                    hard_deadline=time.monotonic()+75.)))
                record = _decision_record(game, blueprint, configurations[arm], spec,
                                          worker_id=worker_id, phase=phase, arm=arm)
                record['cpu_affinity'] = list(cpus)
                messages.put((worker_id, 'record', record))
                barrier.wait(timeout=max(.01, min(120., deadline-time.monotonic())))
        messages.put((worker_id, 'done', None))
    except BaseException as exc:
        messages.put((worker_id, 'error', f'{type(exc).__name__}: {exc}'))


def _valid_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def assess_measurements(measurements, allocations):
    """Require valid work and commitment; never gate on relative speed or scores."""
    failures, paired = [], {}
    phases = {m.get('phase'): m for m in measurements}
    if len(measurements) != 2 or set(phases) != set(PHASES):
        failures.append('Exactly the fixed-work and production measurements are required')
    if (len(allocations) != WORKERS or any(len(g) != THREADS or len(set(g)) != THREADS for g in allocations)
            or len({c for g in allocations for c in g}) != WORKERS*THREADS):
        failures.append('Production CPU allocations must be three disjoint 16-CPU sets')
    for phase in PHASES:
        measurement = phases.get(phase, {})
        specs = (*POSITIONS, *EARLY_POSITIONS) if phase == 'fixed_work' else POSITIONS
        lookup = {s['name']: s for s in specs}
        if (measurement.get('error') or measurement.get('workers_stopped') is not True
                or measurement.get('workers') != WORKERS or measurement.get('threads') != THREADS):
            failures.append(phase+': invalid workers, layout or shutdown')
        rows = measurement.get('records', [])
        expected = {(w, s['name'], a) for w in range(WORKERS) for s in specs for a in ARMS}
        identities = [(r.get('worker_id'), r.get('position'), r.get('arm')) for r in rows]
        if len(identities) != len(expected) or set(identities) != expected:
            failures.append(phase+': missing or duplicate measurement records')
        for row in rows:
            worker, arm, name = row.get('worker_id'), row.get('arm'), row.get('position')
            label = f'{phase}/{worker}/{name}/{arm}'
            spec = lookup.get(name)
            if spec is None or type(worker) is not int or not 0 <= worker < WORKERS or arm not in ARMS:
                failures.append(label+': invalid identity')
                continue
            street = spec['street']
            if (row.get('street') != street or row.get('threads') != THREADS
                    or row.get('card_workers') != CARD_WORKERS or len(allocations) != WORKERS
                    or row.get('cpu_affinity') != allocations[worker]):
                failures.append(label+': configuration or affinity changed')
            wall, cpu = row.get('wall_seconds', math.nan), row.get('cpu_seconds', math.nan)
            if not math.isfinite(wall) or not 0 < wall <= 60.25 or not math.isfinite(cpu) or cpu < 0:
                failures.append(label+': invalid or over-budget timing')
            if row.get('immutable_actual_commit_verified') is not True:
                failures.append(label+': immutable commitment unverified')
            diagnostics, native = row.get('diagnostics', {}), row.get('solver_diagnostics', {})
            applied = row.get('search_applied') is True
            rounds = diagnostics.get('late_completed_iterations', 0)
            if not isinstance(rounds, (int, float)) or not math.isfinite(rounds) or rounds < 0:
                failures.append(label+': invalid work count')
                continue
            mixture = ((rounds/(rounds+64.) if arm == 'sweep_dependent' else .875)
                       if street == 2 else 1.) if applied else 0.
            actual = row.get('deployed_search_mixture', math.nan)
            if not math.isfinite(actual) or abs(actual-mixture) > 1e-10:
                failures.append(label+': incorrect actual deployed mixture')
            if diagnostics.get(f'street_{street}_searched', 0) != int(applied):
                failures.append(label+': contradictory search deployment')
            if not applied and row.get('blueprint_fallback_verified') is not True:
                failures.append(label+': P368 fallback unverified')
            if applied and (row.get('all_hand_commit_available') is not True
                            or row.get('full_hand_mixture_verified') is not True):
                failures.append(label+': full-hand deployed mixture unverified')
            if any(diagnostics.get(k, 0) for k in ('stop_finalization_time_limit',
                    'late_stop_nonfinite_update', 'late_rejected_nonfinite')):
                failures.append(label+': numerical or finalization failure')
            if street < 2:
                if applied or rounds or native:
                    failures.append(label+': early-street P368 policy changed')
            else:
                if phase == 'production' and not applied:
                    failures.append(label+': unsupported production search')
                if phase == 'fixed_work' and rounds != FIXED_WORK_ROUNDS[street]:
                    failures.append(label+': fixed work did not complete exactly')
                peak, contexts = native.get('native_peak_active_workers'), 4 if street == 2 else 0
                if (type(peak) is not int or not 0 <= peak <= THREADS
                        or native.get('native_total_worker_limit') != THREADS
                        or native.get('native_nested_worker_pools') is not False
                        or native.get('native_card_contexts') != contexts
                        or native.get('native_parallel_card_capacity') != contexts
                        or native.get('card_workers') != (4 if street == 2 else 1)):
                    failures.append(label+': invalid or oversubscribed native resources')
                if street == 2:
                    sweeps, counts = native.get('completed_full_sweeps'), native.get('turn_board_counts', {})
                    cards = {str(c) for c in range(52) if c not in spec['board'][:4]}
                    if (type(sweeps) is not int or sweeps < 64 or sweeps != rounds
                            or {str(c) for c in counts} != cards
                            or any(type(n) is not int or n != sweeps for n in counts.values())
                            or native.get('turn_distinct_boards') != 48
                            or native.get('completed_card_evaluations') != 48*sweeps
                            or native.get('completed_seat_evaluations') != 96*sweeps):
                        failures.append(label+': incomplete or unsupported full-sweep accounting')
                for key in ('public_root_sha256', 'range_sha256', 'blueprint_rows_sha256'):
                    if not _valid_digest(row.get(key)):
                        failures.append(label+': missing native input identity '+key)
                if phase == 'fixed_work' and not _valid_digest(row.get('learned_rows_sha256')):
                    failures.append(label+': missing fixed-work learned rows')
            if not _valid_digest(row.get('position_sha256')):
                failures.append(label+': missing position identity')
            paired[(phase, worker, name, arm)] = row
    for phase in PHASES:
        specs = (*POSITIONS, *EARLY_POSITIONS) if phase == 'fixed_work' else POSITIONS
        for worker in range(WORKERS):
            for spec in specs:
                a, b = (paired.get((phase, worker, spec['name'], arm)) for arm in ARMS)
                if a is None or b is None:
                    continue
                keys = ['position_sha256', 'public_root_sha256', 'range_sha256', 'blueprint_rows_sha256']
                if phase == 'fixed_work' and spec['street'] >= 2:
                    keys.append('learned_rows_sha256')
                if any(a.get(k) != b.get(k) for k in keys):
                    failures.append(f'{phase}/{worker}/{spec["name"]}: arm inputs or fixed-work solver output differ')
                if phase == 'fixed_work' and spec['street'] != 2:
                    if a.get('probabilities') != b.get('probabilities') or a.get('search_applied') != b.get('search_applied'):
                        failures.append(f'{worker}/{spec["name"]}: early/river arm parity failed')
    return dict(status='FAIL' if failures else 'PASS', admission_gate_passed=not failures,
        failures=failures, selected_layout=None if failures else dict(workers=WORKERS, threads=THREADS),
        throughput_gate_enabled=False, layout_selection_enabled=False, score_dependent_gate=False)


def run_preflight(checkpoint, output, *, max_seconds=MAX_PREFLIGHT_SECONDS):
    if not math.isfinite(max_seconds) or not 10 < max_seconds <= MAX_PREFLIGHT_SECONDS:
        raise ValueError('Preflight budget must exceed 10s and be at most 2700s')
    from .checkpointing import sha256_file
    from .card_parallel_weight_evaluate import default_configurations
    started = time.monotonic()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output/'preflight.json'
    if target.exists():
        raise FileExistsError('Preflight evidence exists; no automatic rerun')
    configurations = default_configurations(threads=THREADS)
    report = dict(status='FAIL', admission_gate_passed=False, workers_stopped=True,
        checkpoint_sha256=sha256_file(checkpoint), configurations=configurations,
        selected_layout=None, prespecified_layout=dict(workers=WORKERS, threads=THREADS),
        maximum_seconds=max_seconds, decision_seconds=60., seed=PREFLIGHT_SEED,
        measurements=[], positions=list(POSITIONS), fixed_work_rounds=FIXED_WORK_ROUNDS,
        throughput_gate_enabled=False, layout_selection_enabled=False, score_dependent_gate=False,
        fixed_positions_are_not_pilot_hands=True,
        measurement_tolerance_seconds=.25,
        measurement_tolerance_scope='Measurement/scheduler tolerance only; policy deadlines are strictly 60 seconds')
    deadline = started+max_seconds-10.
    try:
        a, b = (dict(configurations[arm]) for arm in ARMS)
        if a.pop('turn_weighting') != ARMS[0] or b.pop('turn_weighting') != ARMS[1] or a != b:
            raise ValueError('Arm configurations differ beyond turn weighting')
        allocations = allocate_cpu_sets(WORKERS, THREADS)
        report['cpu_allocations'] = allocations
        backend = _measure(checkpoint, {}, threads=THREADS, workers=1, phase='backend',
            cpus=allocations[0], deadline=deadline, specs=(), worker_target=_backend_worker)
        report['backend_verification'] = backend
        report['workers_stopped'] &= backend.get('workers_stopped') is True
        records = backend.get('records', [])
        if (backend.get('error') or not report['workers_stopped'] or len(records) != 1
                or records[0].get('verification', {}).get('status') != 'VERIFIED'
                or records[0].get('mixture_algebra', {}).get('status') != 'VERIFIED'):
            raise RuntimeError('Card-parallel numerical or mixture-algebra verification failed')
        _write_json(target, report)
        for phase in PHASES:
            measurement = _measure(checkpoint, configurations, threads=THREADS, workers=WORKERS,
                phase=phase, cpus=[c for group in allocations for c in group], deadline=deadline,
                specs=(*POSITIONS, *EARLY_POSITIONS) if phase == 'fixed_work' else POSITIONS,
                worker_target=_position_worker, seed=PREFLIGHT_SEED)
            report['measurements'].append(measurement)
            report['workers_stopped'] &= measurement.get('workers_stopped') is True
            _write_json(target, report)
            if measurement.get('error') or not report['workers_stopped']:
                raise RuntimeError(measurement.get('error') or 'Measurement worker shutdown unverified')
        report.update(assess_measurements(report['measurements'], allocations))
    except BaseException as exc:
        report.update(status='FAIL', admission_gate_passed=False, selected_layout=None,
                      error=f'{type(exc).__name__}: {exc}')
    finally:
        report['elapsed_seconds'] = time.monotonic()-started
        _write_json(target, report)
    return report
