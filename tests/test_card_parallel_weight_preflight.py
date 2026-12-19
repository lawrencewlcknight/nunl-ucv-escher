"""Admission requires full-work equivalence and safe production deployment."""
import pytest

from hunl_escher.card_parallel_weight_preflight import (
    ARMS, EARLY_POSITIONS, FIXED_WORK_ROUNDS, PHASES, POSITIONS,
    assess_measurements, run_preflight, verify_mixture_algebra)


def measurements():
    allocations = [list(range(16*w, 16*(w+1))) for w in range(3)]
    result = []
    for phase in PHASES:
        rows = []
        specs = (*POSITIONS, *EARLY_POSITIONS) if phase == 'fixed_work' else POSITIONS
        for worker in range(3):
            for spec in specs:
                street = spec['street']
                for arm in ARMS:
                    rounds = (FIXED_WORK_ROUNDS[street] if phase == 'fixed_work'
                              else 96 if arm == 'sweep_dependent' else 128) if street >= 2 else 0
                    native = {} if street < 2 else dict(native_peak_active_workers=16,
                        native_total_worker_limit=16, native_nested_worker_pools=False,
                        native_card_contexts=4 if street == 2 else 0,
                        native_parallel_card_capacity=4 if street == 2 else 0,
                        card_workers=4 if street == 2 else 1)
                    if street == 2:
                        native.update(completed_full_sweeps=rounds,
                            turn_board_counts={str(c): rounds for c in range(52) if c not in spec['board'][:4]},
                            turn_distinct_boards=48, completed_card_evaluations=48*rounds,
                            completed_seat_evaluations=96*rounds)
                    mixture = ((rounds/(rounds+64.) if arm == 'sweep_dependent' else .875)
                               if street == 2 else 1.) if street >= 2 else 0.
                    rows.append(dict(worker_id=worker, position=spec['name'], street=street,
                        phase=phase, arm=arm, threads=16, card_workers=4,
                        cpu_affinity=allocations[worker], wall_seconds=59., cpu_seconds=420.,
                        immutable_actual_commit_verified=True, all_hand_commit_available=street >= 2,
                        full_hand_mixture_verified=street >= 2, blueprint_fallback_verified=street < 2,
                        search_applied=street >= 2, deployed_search_mixture=mixture,
                        diagnostics={f'street_{street}_searched': int(street >= 2), 'late_completed_iterations': rounds},
                        solver_diagnostics=native, probabilities={1:1.}, position_sha256='a'*64,
                        public_root_sha256='b'*64 if street >= 2 else None,
                        range_sha256='c'*64 if street >= 2 else None,
                        blueprint_rows_sha256='d'*64 if street >= 2 else None,
                        learned_rows_sha256='e'*64 if phase == 'fixed_work' and street >= 2 else None))
        result.append(dict(phase=phase, workers=3, threads=16, records=rows,
                           workers_stopped=True, error=None))
    return result, allocations


def test_slower_candidate_never_changes_prespecified_layout_or_gates_scores():
    rows, allocations = measurements()
    report = assess_measurements(rows, allocations)
    assert report['status'] == 'PASS', report['failures']
    assert report['admission_gate_passed']
    assert report['selected_layout'] == dict(workers=3, threads=16)
    assert not report['throughput_gate_enabled']
    assert not report['layout_selection_enabled']
    assert not report['score_dependent_gate']


@pytest.mark.parametrize('change', [
    lambda rows, cpus: rows.pop(),
    lambda rows, cpus: rows[0]['records'].pop(),
    lambda rows, cpus: rows[0].update(workers_stopped=False),
    lambda rows, cpus: cpus.__setitem__(1, cpus[0]),
    lambda rows, cpus: rows[0]['records'][0].update(deployed_search_mixture=.875),
    lambda rows, cpus: rows[0]['records'][0].update(learned_rows_sha256='f'*64),
    lambda rows, cpus: rows[0]['records'][0].update(range_sha256='f'*64),
    lambda rows, cpus: rows[0]['records'][0].update(public_root_sha256=None),
    lambda rows, cpus: rows[0]['records'][0].update(immutable_actual_commit_verified=False),
    lambda rows, cpus: rows[0]['records'][0].update(full_hand_mixture_verified=False),
    lambda rows, cpus: rows[1]['records'][0].update(wall_seconds=60.26),
    lambda rows, cpus: rows[1]['records'][0].update(search_applied=False),
    lambda rows, cpus: rows[0]['records'][0]['solver_diagnostics'].update(native_peak_active_workers=17),
    lambda rows, cpus: rows[0]['records'][0]['solver_diagnostics'].update(completed_card_evaluations=48),
    lambda rows, cpus: rows[0]['records'][0]['diagnostics'].update(late_completed_iterations=63),
    lambda rows, cpus: rows[0]['records'][0]['diagnostics'].update(stop_finalization_time_limit=1),
    lambda rows, cpus: rows[0]['records'][6].update(probabilities={0:1.}),
    lambda rows, cpus: rows[0]['records'][8].update(probabilities={0:1.}),
])
def test_invalid_isolation_resource_deadline_or_commitment_fails_closed(change):
    rows, allocations = measurements()
    change(rows, allocations)
    report = assess_measurements(rows, allocations)
    assert report['status'] == 'FAIL'
    assert not report['admission_gate_passed']
    assert report['selected_layout'] is None


def test_full_hand_formula_check_exercises_omitted_actions_and_river_parity():
    result = verify_mixture_algebra()
    assert result['status'] == 'VERIFIED'
    assert result['all_hand_rows_checked'] == 1326*2*2*3
    assert result['omitted_actions_verified']
    assert result['river_parity_verified']


def test_real_commit_boundary_records_identical_fixed_work_inputs(monkeypatch):
    from dataclasses import asdict
    from hunl_escher.card_parallel_weight_preflight import _decision_record, fixed_position
    from hunl_escher.card_parallel_weight_search import CardParallelWeightConfig
    from hunl_escher.game import load_hunl_game
    from test_card_parallel_search import Uniform, fake_backend
    game = load_hunl_game()
    view = fixed_position(game, POSITIONS[0]).decision_view()
    fake_backend(monkeypatch, view, 64)
    rows = [_decision_record(game, Uniform(), asdict(CardParallelWeightConfig(turn_weighting=arm)),
        POSITIONS[0], worker_id=0, phase='fixed_work', arm=arm) for arm in ARMS]
    for key in ('public_root_sha256', 'range_sha256', 'blueprint_rows_sha256', 'learned_rows_sha256'):
        assert rows[0][key] == rows[1][key]
        assert len(rows[0][key]) == 64
    for row in rows:
        assert row['full_hand_mixture_verified']
        assert row['immutable_actual_commit_verified']
        assert row['all_hand_commit_available']
    assert rows[0]['deployed_search_mixture'] == .5
    assert rows[1]['deployed_search_mixture'] == .875


@pytest.mark.parametrize('seconds', [0., 10., float('nan'), 2701.])
def test_preflight_budget_cannot_be_unbounded(seconds, tmp_path):
    with pytest.raises(ValueError):
        run_preflight('unused', tmp_path, max_seconds=seconds)


def test_existing_preflight_evidence_cannot_be_overwritten(tmp_path):
    (tmp_path/'preflight.json').write_text('{}')
    with pytest.raises(FileExistsError):
        run_preflight('unused', tmp_path)


def test_preflight_binds_production_configuration_and_requires_numerical_verification(monkeypatch, tmp_path):
    from hunl_escher import card_parallel_weight_preflight as preflight
    from hunl_escher.card_parallel_weight_evaluate import default_configurations
    rows, allocations = measurements()
    monkeypatch.setattr(preflight, 'allocate_cpu_sets', lambda *a: allocations)
    calls = []
    def measure(checkpoint, configurations, **options):
        calls.append((configurations, options))
        if options['phase'] == 'backend':
            return dict(workers_stopped=True, error=None, records=[dict(
                verification=dict(status='VERIFIED'), mixture_algebra=dict(status='VERIFIED'))])
        return next(row for row in rows if row['phase'] == options['phase'])
    monkeypatch.setattr(preflight, '_measure', measure)
    checkpoint = tmp_path/'checkpoint.pt'
    checkpoint.write_bytes(b'fixed checkpoint test fixture')
    report = run_preflight(checkpoint, tmp_path/'qualification')
    assert report['status'] == 'PASS', report
    assert report['workers_stopped'] is True
    assert report['configurations'] == default_configurations()
    assert report['configurations']['fixed']['seed'] == 20261230
    assert report['selected_layout'] == dict(workers=3, threads=16)
    assert [options['phase'] for _, options in calls] == ['backend', 'fixed_work', 'production']
    assert all(options['workers'] == 3 and options['threads'] == 16 for _, options in calls[1:])
    assert (tmp_path/'qualification'/'preflight.json').exists()


def test_failed_backend_shutdown_stops_before_any_measurement(monkeypatch, tmp_path):
    from hunl_escher import card_parallel_weight_preflight as preflight
    monkeypatch.setattr(preflight, 'allocate_cpu_sets', lambda *a: [list(range(w*16, (w+1)*16)) for w in range(3)])
    phases = []
    def measure(checkpoint, configurations, **options):
        phases.append(options['phase'])
        return dict(workers_stopped=False, error='backend timeout', records=[])
    monkeypatch.setattr(preflight, '_measure', measure)
    checkpoint = tmp_path/'checkpoint.pt'
    checkpoint.write_bytes(b'checkpoint')
    report = run_preflight(checkpoint, tmp_path/'qualification')
    assert report['status'] == 'FAIL'
    assert not report['admission_gate_passed']
    assert not report['workers_stopped']
    assert phases == ['backend']
