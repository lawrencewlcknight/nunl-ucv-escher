"""Counterbalanced fixed-input scaling is descriptive, fail-closed on validity."""
from copy import deepcopy

import pytest

from hunl_escher.card_parallel_slumbot_preflight import (
    PHASES, RIVER_POSITION, TURN_POSITIONS, assess_measurements, run_preflight)


def measurements():
    allocations = {16: [list(range(16*w, 16*(w+1))) for w in range(3)],
                  12: [list(range(16*w, 16*w+12)) for w in range(3)]}
    result = []
    for phase, threads in (*PHASES, ('river16', 16)):
        records = []
        specs = (RIVER_POSITION,) * 3 if phase == 'river16' else TURN_POSITIONS
        for worker, spec in enumerate(specs):
            # Deliberately slower16-vCPU rate: slowdown must not gate scoring.
            sweeps = 80 if threads == 16 else 128
            records.append(dict(phase=phase, threads=threads, card_workers=4,
                position=spec['name'], street=spec['street'], worker_id=worker,
                wall_seconds=59., cpu_seconds=59.*threads*.5,
                cpu_affinity=allocations[threads][worker],
                immutable_actual_commit_verified=True,
                deployed_search_mixture=.875 if spec['street'] == 2 else 1.,
                diagnostics=dict(searched_decisions=1, late_completed_iterations=sweeps),
                solver_diagnostics=dict(completed_full_sweeps=sweeps,
                    native_peak_active_workers=threads, native_total_worker_limit=threads,
                    native_nested_worker_pools=False,
                    native_card_contexts=4 if spec['street'] == 2 else 0,
                    native_parallel_card_capacity=4 if spec['street'] == 2 else 0,
                    card_workers=4 if spec['street'] == 2 else 1,
                    turn_board_counts={str(c): sweeps for c in range(52) if c not in spec['board'][:4]},
                    turn_distinct_boards=48, completed_card_evaluations=48*sweeps,
                    completed_seat_evaluations=96*sweeps),
                public_root_sha256=str(worker)*64, range_sha256=str(worker)*64,
                position_sha256=str(worker)*64))
        result.append(dict(phase=phase, threads=threads, workers=3, error=None,
                           workers_stopped=True, records=records))
    return result, allocations


def test_counterbalanced_slower_16_cpu_rate_remains_descriptive():
    rows, allocations = measurements()
    result = assess_measurements(rows, allocations)
    assert result['status'] == 'PASS', result['failures']
    assert result['admission_gate_passed']
    assert not result['throughput_gate_enabled']
    assert not result['layout_selection_enabled']
    assert result['production_layout'] == dict(workers=3, threads=16)
    assert len(result['resource_comparisons']) == 3
    for position in result['resource_comparisons']:
        assert position['mean_sixteen_over_twelve'] == pytest.approx(80/128)
        assert [r['order'] for r in position['rounds']] == [[12,16], [16,12]]


@pytest.mark.parametrize('mutation', [
    lambda m,a: m.pop(),
    lambda m,a: m.append(deepcopy(m[0])),
    lambda m,a: m[0]['records'].pop(),
    lambda m,a: m[0].update(workers_stopped=False),
    lambda m,a: m[0].update(error='worker failed'),
    lambda m,a: m[0].update(threads=16),
    lambda m,a: m[0]['records'][0].update(threads=16),
    lambda m,a: m[0]['records'][0].update(card_workers=8),
    lambda m,a: m[0]['records'][0].update(cpu_affinity=a[12][1]),
    lambda m,a: a[12].__setitem__(1,a[12][0]),
    lambda m,a: m[0]['records'][0].update(wall_seconds=61.),
    lambda m,a: m[0]['records'][0].update(cpu_seconds=float('nan')),
    lambda m,a: m[0]['records'][0].update(immutable_actual_commit_verified=False),
    lambda m,a: m[0]['records'][0].update(deployed_search_mixture=.8),
    lambda m,a: m[-1]['records'][0].update(deployed_search_mixture=.875),
    lambda m,a: m[0]['records'][0]['diagnostics'].update(searched_decisions=0),
    lambda m,a: m[0]['records'][0]['solver_diagnostics'].update(native_peak_active_workers=13),
    lambda m,a: m[0]['records'][0]['solver_diagnostics'].update(native_total_worker_limit=16),
    lambda m,a: m[0]['records'][0]['solver_diagnostics'].update(native_nested_worker_pools=True),
    lambda m,a: m[0]['records'][0]['solver_diagnostics'].update(native_card_contexts=5),
    lambda m,a: m[0]['records'][0]['solver_diagnostics'].update(native_parallel_card_capacity=5),
    lambda m,a: m[0]['records'][0]['solver_diagnostics'].update(card_workers=5),
    lambda m,a: m[0]['records'][0]['diagnostics'].update(stop_finalization_time_limit=1),
    lambda m,a: m[0]['records'][0]['solver_diagnostics'].update(completed_card_evaluations=1),
    lambda m,a: m[0]['records'][0]['solver_diagnostics'].update(completed_full_sweeps=63),
    lambda m,a: m[0]['records'][0]['solver_diagnostics']['turn_board_counts'].update({'0':1}),
    lambda m,a: m[1]['records'][0].update(range_sha256='a'*64),
    lambda m,a: m[2]['records'][0].update(public_root_sha256='a'*64),
    lambda m,a: m[0]['records'][0].update(position_sha256='missing'),
])
def test_invalid_scaling_or_supported_output_prevents_provider_calls(mutation):
    rows, allocations = measurements()
    mutation(rows, allocations)
    result = assess_measurements(rows, allocations)
    assert result['status'] == 'FAIL'
    assert result['failures']
    assert not result['admission_gate_passed']


def test_preflight_never_overwrites_existing_evidence(tmp_path):
    (tmp_path/'preflight.json').write_text('{}')
    with pytest.raises(FileExistsError):
        run_preflight('unused-checkpoint', tmp_path)


@pytest.mark.parametrize('seconds', [0., 10., float('nan'), 3601.])
def test_preflight_budget_is_bounded(seconds, tmp_path):
    with pytest.raises(ValueError):
        run_preflight('unused-checkpoint', tmp_path, max_seconds=seconds)


def _fallback(row, sweeps=19):
    row.update(deployed_search_mixture=0., search_applied=False, blueprint_fallback_verified=True)
    row['diagnostics'].update(searched_decisions=0, fallback_decisions=1, late_completed_iterations=sweeps)
    native = row['solver_diagnostics']
    native.update(completed_full_sweeps=sweeps, completed_card_evaluations=48*sweeps,
                  completed_seat_evaluations=96*sweeps, turn_distinct_boards=48 if sweeps else 0)
    native['turn_board_counts'] = {card:sweeps for card in native['turn_board_counts']}


def test_correct_12_thread_low_support_fallback_does_not_gate_16_thread_play():
    rows, allocations = measurements()
    for phase in (0, 3):
        for row in rows[phase]['records']:
            _fallback(row)
    result = assess_measurements(rows, allocations)
    assert result['status'] == 'PASS', result['failures']
    for position in result['resource_comparisons']:
        assert position['mean_sixteen_over_twelve'] == pytest.approx(80/19)
        assert all(not r['twelve_thread_search_applied'] for r in position['rounds'])


def test_12_thread_preprocessing_fallback_reports_missing_scaling_comparison():
    rows, allocations = measurements()
    row = rows[0]['records'][0]
    _fallback(row, 0)
    row.update(solver_diagnostics={}, range_sha256=None, public_root_sha256=None)
    result = assess_measurements(rows, allocations)
    assert result['status'] == 'PASS', result['failures']
    record = result['resource_comparisons'][0]['rounds'][0]
    assert not record['same_native_inputs_verified']
    assert record['sixteen_over_twelve'] is None


def test_16_thread_production_still_requires_supported_search():
    rows, allocations = measurements()
    _fallback(rows[1]['records'][0])
    result = assess_measurements(rows, allocations)
    assert result['status'] == 'FAIL'
    assert any('unsupported production' in f for f in result['failures'])
