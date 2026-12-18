"""Retain functional admission checks while reporting lower speed without rejection."""
from copy import deepcopy
import math

import pytest

from hunl_escher import combined_slumbot_preflight as preflight
from hunl_escher import combined_slumbot_config as config


def qualified_measurement():
    cpu_sets = [list(range(12 * i, 12 * (i + 1))) for i in range(4)]
    records = []
    for worker in range(4):
        for spec in preflight.POSITIONS:
            rounds = math.ceil(config.REFERENCE_POSITION_RATES[spec['name']] * 59)
            solver = dict(completed_full_sweeps=rounds, turn_distinct_boards=48,
                turn_board_counts={str(c): rounds for c in range(52) if c not in spec['board'][:4]},
                completed_card_evaluations=48 * rounds, completed_seat_evaluations=96 * rounds)
            records.append(dict(position=spec['name'], street=spec['street'],
                worker_id=worker, arm='combined', cpu_affinity=cpu_sets[worker],
                wall_seconds=59., cpu_seconds=480., immutable_actual_commit_verified=True,
                deployed_search_mixture=rounds/(rounds+64),
                diagnostics=dict(searched_decisions=1, late_completed_iterations=rounds),
                solver_diagnostics=solver))
    return dict(records=records, workers=4, threads=12, workers_stopped=True, error=None), cpu_sets


def test_records_reference_comparison_under_full_concurrent_load():
    measurement, cpus = qualified_measurement()
    result = preflight.assess_measurement(measurement, cpus)
    assert result['status'] == 'PASS'
    assert result['admission_gate_passed']
    assert result['throughput_gate_enabled'] is False
    assert result['reference_rate_comparison'] == 'diagnostic_only'
    assert all(r['retention'] >= .9 for r in result['resource_comparisons'].values())


@pytest.mark.parametrize('defect', ['duplicate', 'affinity', 'timing', 'commitment',
    'partial_sweep', 'fallback', 'lost_finalization', 'shutdown', 'nonfinite'])
def test_qualification_fails_closed(defect):
    measurement, cpus = qualified_measurement()
    row = measurement['records'][0]
    if defect == 'duplicate':
        measurement['records'][-1] = deepcopy(row)
    elif defect == 'affinity':
        row['cpu_affinity'] = cpus[1]
    elif defect == 'timing':
        row['wall_seconds'] = 61
    elif defect == 'commitment':
        row['immutable_actual_commit_verified'] = False
    elif defect == 'partial_sweep':
        row['solver_diagnostics']['completed_card_evaluations'] -= 1
    elif defect == 'fallback':
        row['diagnostics']['searched_decisions'] = 0
    elif defect == 'lost_finalization':
        row['diagnostics']['stop_finalization_time_limit'] = 1
    elif defect == 'shutdown':
        measurement['workers_stopped'] = False
    elif defect == 'nonfinite':
        row['deployed_search_mixture'] = float('nan')
    result = preflight.assess_measurement(measurement, cpus)
    assert result['status'] == 'FAIL'
    assert not result['admission_gate_passed']
    assert result['failures']


@pytest.mark.parametrize('retention', [.80, .85, .878, .892])
def test_lower_throughput_is_recorded_but_does_not_reject_supported_search(retention):
    measurement, cpus = qualified_measurement()
    for row in measurement['records']:
        rounds = math.floor(row['diagnostics']['late_completed_iterations'] * retention)
        row['diagnostics']['late_completed_iterations'] = rounds
        row['deployed_search_mixture'] = rounds/(rounds+64)
        row['solver_diagnostics'].update(completed_full_sweeps=rounds,
            completed_card_evaluations=48*rounds, completed_seat_evaluations=96*rounds)
        row['solver_diagnostics']['turn_board_counts'] = {
            key: rounds for key in row['solver_diagnostics']['turn_board_counts']}
    result = preflight.assess_measurement(measurement, cpus)
    assert result['status'] == 'PASS'
    assert result['admission_gate_passed']
    assert not result['failures'] and not result['throughput_gate_enabled']
    assert all(0 < r['retention'] < .9 for r in result['resource_comparisons'].values())
    # Diagnostic-only throughput must not admit partial updates or unsafe play.
    measurement['records'][0]['solver_diagnostics']['completed_card_evaluations'] -= 1
    assert preflight.assess_measurement(measurement, cpus)['status'] == 'FAIL'


def test_no_automatic_fallback_to_smaller_thread_allocation():
    measurement, cpus = qualified_measurement()
    measurement['threads'] = 8
    assert preflight.assess_measurement(measurement, cpus)['status'] == 'FAIL'


def test_bounded_measurement_shutdown_and_provenance_saved(tmp_path, monkeypatch):
    checkpoint = tmp_path/'P368.pkl'
    checkpoint.write_bytes(b'fixture')
    measurement, cpus = qualified_measurement()
    monkeypatch.setattr(preflight, 'allocate_cpu_sets', lambda *args: cpus)
    def measure(*args, **kwargs):
        assert kwargs['workers'] == 4
        assert kwargs['threads'] == 12
        assert kwargs['seed'] == preflight.PREFLIGHT_SEED
        assert kwargs['worker_target'] is preflight._position_worker
        return measurement
    monkeypatch.setattr(preflight, '_measure', measure)
    report = preflight.run_preflight(checkpoint, tmp_path/'qualification')
    assert report['status'] == 'PASS'
    assert report['cpu_sets'] == cpus
    assert report['workers_stopped']
    assert (tmp_path/'qualification'/'preflight.json').exists()
    with pytest.raises(FileExistsError):
        preflight.run_preflight(checkpoint, tmp_path/'qualification')
