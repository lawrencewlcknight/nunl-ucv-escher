"""Resource selection is predeclared, fully measured, and independent of scores."""
from copy import deepcopy
from types import SimpleNamespace
import time

import pytest

from hunl_escher import sweep_isolation_preflight as preflight


def measurements(ratio=1.):
    data = []
    for threads, workers in ((12, 2), (8, 3)):
        records = []
        for worker in range(workers):
            for spec in preflight.POSITIONS:
                for arm in preflight.ARMS:
                    rounds = 128 if arm == 'sweep' and spec['street'] == 2 else 2048
                    if threads == 8:
                        rounds = int(rounds * ratio)
                    mixture = rounds / (rounds + 64.)
                    swept = arm == 'sweep' and spec['street'] == 2
                    cards = [c for c in range(52) if c not in spec['board'][:4]]
                    board_counts = {str(c): rounds if swept else rounds // 48 + int(i < rounds % 48)
                                    for i, c in enumerate(cards)}
                    records.append(dict(worker_id=worker, position=spec['name'], street=spec['street'],
                        arm=arm, wall_seconds=59.5, immutable_actual_commit_verified=True,
                        cpu_affinity=list(range(worker * threads, (worker + 1) * threads)),
                        deployed_search_mixture=mixture,
                        diagnostics=dict(searched_decisions=1, late_completed_iterations=rounds),
                        solver_diagnostics=dict(completed_full_sweeps=rounds if swept else 0,
                            completed_card_evaluations=(48 if swept else 1) * rounds,
                            completed_seat_evaluations=(96 if swept else 2) * rounds,
                            turn_distinct_boards=48,
                            turn_board_counts=board_counts)))
        data.append(dict(phase=f'concurrent{threads}', threads=threads, workers=workers,
                         records=records, workers_stopped=True, error=None))
    return data


def test_qualified_three_matches_selected_without_poker_score():
    result = preflight.assess_measurements(measurements())
    assert result['status'] == 'PASS' and result['admission_gate_passed']
    assert result['selected_layout'] == dict(workers=3, threads=8)
    assert all(r['eight_over_twelve'] == 1 for positions in result['resource_comparisons'].values()
               for r in positions.values())


def test_reduced_useful_work_selects_two_matches():
    result = preflight.assess_measurements(measurements(.8))
    assert result['status'] == 'PASS'
    assert result['selected_layout'] == dict(workers=2, threads=12)
    assert result['layout_assessments']['concurrent8']['insufficient']


def test_one_bad_position_cannot_hide_in_aggregate_throughput():
    data = measurements()
    for r in data[1]['records']:
        if r['position'] == 'river' and r['arm'] == 'sampled':
            r['diagnostics']['late_completed_iterations'] //= 2
            rounds = r['diagnostics']['late_completed_iterations']
            r['deployed_search_mixture'] = rounds / (rounds + 64.)
    assert preflight.assess_measurements(data)['selected_layout'] == dict(workers=2, threads=12)


def test_clean_eight_thread_fallback_uses_twelve_thread_baseline():
    data = measurements()
    r = data[1]['records'][0]
    r['diagnostics']['searched_decisions'] = 0
    r['deployed_search_mixture'] = 0.
    result = preflight.assess_measurements(data)
    assert result['status'] == 'PASS' and result['selected_layout']['threads'] == 12


@pytest.mark.parametrize('kind', ['missing', 'duplicate', 'phase', 'threads', 'overlap', 'alive',
    'deadline', 'nan', 'commit', 'base_fallback', 'mixture', 'partial_sweep', 'counter', 'nonfinite'])
def test_invalid_evidence_fails_closed_instead_of_silently_choosing_a_layout(kind):
    data = measurements()
    r = data[1]['records'][0]
    if kind == 'missing': data[0]['records'].pop()
    elif kind == 'duplicate': data[1]['records'][-1] = deepcopy(r)
    elif kind == 'phase': data[1]['phase'] = 'unknown'
    elif kind == 'threads': data[1]['threads'] = 12
    elif kind == 'overlap':
        for row in data[1]['records']: row['cpu_affinity'] = list(range(8))
    elif kind == 'alive': data[1]['workers_stopped'] = False
    elif kind == 'deadline': r['wall_seconds'] = 60.251
    elif kind == 'nan': r['wall_seconds'] = float('nan')
    elif kind == 'commit': r['immutable_actual_commit_verified'] = False
    elif kind == 'base_fallback': data[0]['records'][0]['diagnostics']['searched_decisions'] = 0
    elif kind == 'mixture': r['deployed_search_mixture'] = .1
    elif kind == 'partial_sweep': r['solver_diagnostics']['completed_card_evaluations'] -= 1
    elif kind == 'counter': r['diagnostics']['late_completed_iterations'] = 100
    else: r['diagnostics']['late_stop_nonfinite_update'] = 1
    result = preflight.assess_measurements(data)
    assert result['status'] == 'FAIL'
    assert not result['admission_gate_passed'] and result['selected_layout'] is None


def test_measured_layout_choice_never_reads_winnings():
    data = measurements()
    baseline = preflight.assess_measurements(data)
    for layout in data:
        for row in layout['records']:
            row['bb100'] = -100000 if row['arm'] == 'combined' else 100000
    assert preflight.assess_measurements(data) == baseline


@pytest.mark.parametrize('kind', ['sweeps', 'cards', 'seats', 'coverage'])
def test_sampled_counter_corruption_cannot_qualify(kind):
    data = measurements()
    row = next(r for r in data[0]['records'] if r['arm'] == 'sampled' and r['street'] == 2)
    counters = row['solver_diagnostics']
    if kind == 'sweeps':
        counters['completed_full_sweeps'] = row['diagnostics']['late_completed_iterations']
    elif kind == 'cards':
        counters['completed_card_evaluations'] *= 48
    elif kind == 'seats':
        counters['completed_seat_evaluations'] -= 1
    else:
        counters['turn_board_counts'][next(iter(counters['turn_board_counts']))] = 0
    result = preflight.assess_measurements(data)
    assert result['status'] == 'FAIL' and not result['admission_gate_passed']


def test_fixed_positions_are_blocker_valid_and_reproducible():
    from hunl_escher.game import load_hunl_game
    assert preflight.POSITIONS == preflight._fixed_specs()
    for spec in preflight.POSITIONS:
        state = preflight.fixed_position(load_hunl_game(), spec)
        assert len(state._cards) == len(set(state._cards))
        assert state.decision_view().street == spec['street']


@pytest.mark.parametrize('budget', [0, -1, 2701, float('nan'), float('inf')])
def test_preflight_budget_is_bounded_before_reading_checkpoint(tmp_path, budget):
    with pytest.raises(ValueError):
        preflight.run_preflight(tmp_path/'missing', tmp_path/'out', max_seconds=budget)


@pytest.mark.parametrize('verified', [True, False])
def test_orchestration_verifies_numerics_before_resource_selection(tmp_path, monkeypatch, verified):
    checkpoint = tmp_path/'checkpoint'
    checkpoint.write_bytes(b'fixture identity')
    monkeypatch.setattr(preflight, 'allocate_cpu_sets', lambda workers, threads:
        [list(range(i*threads, (i+1)*threads)) for i in range(workers)])
    monkeypatch.setattr(preflight, '_verify_backends', lambda *args: dict(workers_stopped=True,
        backends={arm: dict(verification=dict(status='VERIFIED' if verified else 'FAILED'))
                  for arm in preflight.ARMS}))
    monkeypatch.setattr(preflight, 'default_configurations', lambda threads: {'threads': threads})
    seen = []
    def measure(*args, **kwargs):
        seen.append(kwargs)
        return next(m for m in measurements() if m['phase'] == kwargs['phase'])
    monkeypatch.setattr(preflight, '_measure', measure)
    report = preflight.run_preflight(checkpoint, tmp_path/'out')
    assert report['status'] == ('PASS' if verified else 'FAIL')
    assert [v['workers'] for v in seen] == ([2, 3] if verified else [])
    assert report['workers_stopped']
    assert (tmp_path/'out'/'engineering_preflight.json').exists()
    if verified:
        assert report['configurations'] == {'threads': 8}


def test_resource_worker_records_clean_fallback_and_finishes_all_fixed_cases(monkeypatch):
    from hunl_escher import combined_affinity
    monkeypatch.setattr(combined_affinity, 'apply_cpu_set', lambda cpus: cpus)
    monkeypatch.setattr(preflight, '_initialize', lambda *args: (None, None))
    record = measurements()[1]['records'][0]
    record['diagnostics']['searched_decisions'] = 0
    record['deployed_search_mixture'] = 0.
    calls, events = [], []
    def decide(*args, **kwargs):
        calls.append(kwargs)
        return deepcopy(record)
    monkeypatch.setattr(preflight, '_decision_record', decide)
    preflight._position_worker('checkpoint', {}, preflight.POSITIONS, list(range(8)), 0, 'concurrent8',
        SimpleNamespace(wait=lambda **kwargs: None), SimpleNamespace(put=events.append), time.monotonic()+1000)
    assert len(calls) == len(preflight.POSITIONS)*len(preflight.ARMS)
    assert events[-1][1] == 'done'
