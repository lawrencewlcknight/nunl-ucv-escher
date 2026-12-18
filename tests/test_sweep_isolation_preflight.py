"""Fixed-layout qualification isolates flop search and rejects unsafe evidence."""
from copy import deepcopy
import pytest

from hunl_escher import sweep_isolation_preflight as preflight


# Exact float32 reference and played rows from the failed 20261218 cloud run.
# The latter are normalized by the unchanged BlueprintOracle, not a new policy.
CLOUD_BLUEPRINT_ROWS = (
    ({1: 0.35134944319725037, 2: 0.40079841017723083, 4: 0.19382786750793457,
      5: 0.05291225388646126, 6: 0.0011120003182440996},
     {1: 0.3513494519503767, 2: 0.40079842016227335, 4: 0.19382787233674487,
      5: 0.052912255204657865, 6: 0.0011120003459472296}),
    ({1: 0.31330740451812744, 2: 0.329804003238678, 4: 0.16714084148406982,
      5: 0.189127117395401, 6: 0.000620745646301657},
     {1: 0.31330736933916836, 2: 0.32980396620743846, 4: 0.16714082271706737,
      5: 0.1891270961597231, 6: 0.0006207455766027434}),
    ({1: 0.6502546668052673, 2: 0.19566981494426727, 4: 0.09326171875,
      5: 0.060499291867017746, 6: 0.0003145993105135858},
     {1: 0.6502546071918328, 2: 0.1956697970058344, 4: 0.09326171020004004,
      5: 0.06049928632062068, 6: 0.00031459928167204673}),
)


def measurements():
    data = []
    for phase, specs in (("production", preflight.POSITIONS), ("late_parity", preflight.LATE_POSITIONS)):
        records = []
        for worker in range(2):
            for spec in specs:
                for arm in preflight.ARMS:
                    rounds = preflight.LATE_PARITY_ITERATIONS if phase == 'late_parity' else 128
                    flop = spec['street'] == 1
                    searched = not flop or arm == 'balanced_flop'
                    mixture = .5 if flop and searched else 0. if flop else rounds / (rounds + 64.)
                    prior = {1: .5, 3: .5}
                    probs = {1: .6, 3: .4} if searched else prior.copy()
                    d = dict(searched_decisions=int(searched), late_completed_iterations=0 if flop else rounds)
                    if flop and searched:
                        d.update(flop_searched_decisions=1, flop_actual_bucket_updates=32,
                            flop_completed_batches=64, flop_branch_coverage_min_sum=.9,
                            flop_actual_bucket_ess=16., flop_stability_checks=8,
                            flop_stability_tv_max_sum=.01, flop_rollout_peak_active_workers=10,
                            flop_rollout_worker_tasks=20, flop_rollout_worker_cpu_seconds=100.)
                    cards = [c for c in range(52) if c not in spec['board'][:4]]
                    records.append(dict(worker_id=worker, position=spec['name'], street=spec['street'],
                        arm=arm, wall_seconds=59.5 if searched else .02,
                        immutable_actual_commit_verified=True,
                        cpu_affinity=list(range(worker * 12, (worker + 1) * 12)),
                        deployed_search_mixture=mixture, probabilities=probs,
                        frozen_blueprint_probabilities=prior,
                        branch_certificate=dict(support_passed=True, stability_passed=True),
                        diagnostics=d, solver_diagnostics=dict(completed_full_sweeps=rounds,
                            completed_card_evaluations=48 * rounds, completed_seat_evaluations=96 * rounds,
                            turn_distinct_boards=48, turn_board_counts={str(c): rounds for c in cards})))
        data.append(dict(phase=phase, threads=12, workers=2, records=records,
            workers_stopped=True, rollout_cleanup_verified=True, error=None))
    return data


def test_fixed_two_match_layout_requires_flop_deployment_and_equal_work_late_parity():
    result = preflight.assess_measurements(measurements())
    assert result['status'] == 'PASS' and result['admission_gate_passed']
    assert result['selected_layout'] == dict(workers=2, threads=12)
    assert result['accepted_fixed_flops_by_worker'] == {'0': 3, '1': 3}
    assert all(row['max_action_difference'] == 0 for row in result['late_parity'])
    assert result['performance_gate'] is False


def test_clean_flop_fallback_can_qualify_if_another_fixed_case_deploys():
    data = measurements()
    row = data[0]['records'][0]
    row['diagnostics'].update(searched_decisions=0, flop_searched_decisions=0, flop_fallback_decisions=1)
    row['deployed_search_mixture'] = 0.
    assert preflight.assess_measurements(data)['status'] == 'PASS'


def test_actual_cloud_softmax_roundoff_does_not_reject_unchanged_control():
    data = measurements()
    for row in data[0]['records']:
        if row['street'] == 1 and row['arm'] == 'combined':
            index = next(i for i, spec in enumerate(preflight.POSITIONS[:3]) if spec['name'] == row['position'])
            raw, actual = CLOUD_BLUEPRINT_ROWS[index]
            # Saved JSON reference keys and live integer action keys both work.
            row['frozen_blueprint_probabilities'] = {str(action): value for action, value in raw.items()}
            row['probabilities'] = actual.copy()
    unchanged = deepcopy(data)
    assert preflight.assess_measurements(data)['status'] == 'PASS'
    assert data == unchanged  # Reassessment must not rewrite historical rows.
    assert preflight.PREFLIGHT_REVISION == 3


@pytest.mark.parametrize('defect', ['shifted', 'played_nan', 'played_negative', 'played_mass',
    'played_missing', 'reference_nan', 'reference_negative', 'reference_empty', 'reference_missing',
    'duplicate_key_alias'])
def test_normalized_reference_comparison_keeps_existing_policy_checks(defect):
    raw, actual = (dict(row) for row in CLOUD_BLUEPRINT_ROWS[1])
    if defect == 'shifted': actual[1] += 2e-8; actual[2] -= 2e-8
    elif defect == 'played_nan': actual[1] = float('nan')
    elif defect == 'played_negative': actual[6] = -.001
    elif defect == 'played_mass': actual = raw.copy()
    elif defect == 'played_missing': actual.pop(6)
    elif defect == 'reference_nan': raw[1] = float('nan')
    elif defect == 'reference_negative': raw[6] = -.001
    elif defect == 'reference_empty': raw = {}
    elif defect == 'reference_missing': raw.pop(6)
    elif defect == 'duplicate_key_alias': actual['1'] = actual[1]
    data = measurements()
    control = data[0]['records'][1]
    control.update(frozen_blueprint_probabilities=raw, probabilities=actual)
    assert preflight.assess_measurements(data)['status'] == 'FAIL'


def test_capture_normalizes_reference_without_changing_played_probabilities(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from hunl_escher.game import load_hunl_game
    from hunl_escher.modicum import HANDS
    raw, actual = CLOUD_BLUEPRINT_ROWS[1]
    game, spec = load_hunl_game(), preflight.POSITIONS[1]
    view = preflight.fixed_position(game, spec).decision_view()
    native = {view.native_actions[action]: value for action, value in actual.items()}
    blueprint = SimpleNamespace(action_probabilities_from_view=lambda view: raw.copy())
    policy = SimpleNamespace(action_probabilities_from_view=lambda *a, **kw: actual.copy(),
        last_rows=None, beliefs=SimpleNamespace(likelihood=lambda view, action: np.full(len(HANDS), native[action])),
        diagnostics=lambda: {}, close=lambda: None)
    monkeypatch.setattr(preflight, 'search_factory', lambda *args: policy)
    record = preflight._decision_record(game, blueprint, preflight.default_configurations(), spec,
        worker_id=0, phase='production', arm='combined')
    assert record['frozen_blueprint_probabilities'] == actual
    assert record['probabilities'] == actual


def test_equal_work_river_can_correctly_fall_back_identically():
    # The actual P368 river fixture fails the common equilibrium certificate
    # at 64 rounds. This must not reject identical late-street implementations.
    data = measurements()
    for row in data[1]['records']:
        if row['street'] == 3:
            row['diagnostics'].update(searched_decisions=0, river_rejected_certificate=1)
            row['deployed_search_mixture'] = 0.
            row['probabilities'] = row['frozen_blueprint_probabilities'].copy()
    result = preflight.assess_measurements(data)
    assert result['status'] == 'PASS'
    assert any(not row['both_deployed_search'] for row in result['late_parity'])
    # Matching displayed rows alone must not hide a different admission path.
    data[1]['records'][2]['diagnostics']['searched_decisions'] = 1
    assert preflight.assess_measurements(data)['status'] == 'FAIL'


@pytest.mark.parametrize('kind', ['missing', 'duplicate', 'phase', 'threads', 'overlap', 'alive',
    'descendants', 'deadline', 'nan', 'commit', 'late_fallback', 'mixture', 'partial_sweep',
    'counter', 'nonfinite', 'control_flop', 'control_policy', 'support', 'ess', 'stability',
    'certificate', 'pending', 'childwork', 'all_fallback', 'parity', 'parity_work'])
def test_invalid_evidence_fails_closed(kind):
    data = measurements()
    flop = data[0]['records'][0]
    control = data[0]['records'][1]
    late = next(row for row in data[0]['records'] if row['street'] == 2)
    if kind == 'missing': data[0]['records'].pop()
    elif kind == 'duplicate': data[0]['records'][-1] = deepcopy(flop)
    elif kind == 'phase': data[1]['phase'] = 'unknown'
    elif kind == 'threads': data[0]['threads'] = 8
    elif kind == 'overlap':
        for row in data[0]['records']: row['cpu_affinity'] = list(range(12))
    elif kind == 'alive': data[0]['workers_stopped'] = False
    elif kind == 'descendants': data[0]['rollout_cleanup_verified'] = False
    elif kind == 'deadline': flop['wall_seconds'] = 60.251
    elif kind == 'nan': flop['wall_seconds'] = float('nan')
    elif kind == 'commit': flop['immutable_actual_commit_verified'] = False
    elif kind == 'late_fallback': late['diagnostics']['searched_decisions'] = 0
    elif kind == 'mixture': late['deployed_search_mixture'] = .1
    elif kind == 'partial_sweep': late['solver_diagnostics']['completed_card_evaluations'] -= 1
    elif kind == 'counter': late['diagnostics']['late_completed_iterations'] = 100
    elif kind == 'nonfinite': late['diagnostics']['late_stop_nonfinite_update'] = 1
    elif kind == 'control_flop': control['diagnostics']['searched_decisions'] = 1
    elif kind == 'control_policy': control['probabilities'] = {1: .4, 3: .6}
    elif kind == 'support': flop['diagnostics']['flop_branch_coverage_min_sum'] = .01
    elif kind == 'ess': flop['diagnostics']['flop_actual_bucket_ess'] = 1.
    elif kind == 'stability': flop['diagnostics']['flop_stability_tv_max_sum'] = 1.
    elif kind == 'certificate': flop['branch_certificate']['support_passed'] = False
    elif kind == 'pending': flop['diagnostics']['flop_backend_pending_minibatch'] = 1
    elif kind == 'childwork':
        for row in data[0]['records']: row['diagnostics']['flop_rollout_worker_cpu_seconds'] = 0.
    elif kind == 'all_fallback':
        for row in data[0]['records']:
            if row['street'] == 1 and row['arm'] == 'balanced_flop':
                row['diagnostics'].update(searched_decisions=0, flop_searched_decisions=0, flop_fallback_decisions=1)
                row['deployed_search_mixture'] = 0.
    elif kind == 'parity': data[1]['records'][0]['probabilities'] = {1: .61, 3: .39}
    elif kind == 'parity_work': data[1]['records'][0]['diagnostics']['late_completed_iterations'] -= 1
    result = preflight.assess_measurements(data)
    assert result['status'] == 'FAIL'
    assert not result['admission_gate_passed'] and result['selected_layout'] is None


def test_qualification_never_uses_winnings_or_a_historical_throughput_threshold():
    data = measurements()
    baseline = preflight.assess_measurements(data)
    for phase in data:
        for row in phase['records']:
            row['bb100'] = -100000 if row['arm'] == 'balanced_flop' else 100000
            row['historical_throughput_ratio'] = .01
    assert preflight.assess_measurements(data) == baseline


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


@pytest.mark.parametrize('fault', [None, 'backend', 'adapter', 'cleanup'])
def test_orchestration_verifies_numerics_and_adapters_before_fixed_layout(tmp_path, monkeypatch, fault):
    checkpoint = tmp_path/'checkpoint'
    checkpoint.write_bytes(b'fixture identity')
    monkeypatch.setattr(preflight, 'allocate_cpu_sets', lambda workers, threads:
        [list(range(i*threads, (i+1)*threads)) for i in range(workers)])
    monkeypatch.setattr(preflight, '_verify_backends', lambda *args: dict(workers_stopped=fault != 'cleanup',
        backends={arm: dict(verification=dict(status='FAILED' if fault == 'backend' else 'VERIFIED'))
                  for arm in ('combined', 'flop')},
        adapter_validation=dict(status='FAILED' if fault == 'adapter' else 'VERIFIED', workers_stopped=True)))
    seen = []
    def measure(*args, **kwargs):
        seen.append(kwargs)
        return next(m for m in measurements() if m['phase'] == kwargs['phase'])
    monkeypatch.setattr(preflight, '_measure', measure)
    report = preflight.run_preflight(checkpoint, tmp_path/'out')
    assert report['status'] == ('PASS' if fault is None else 'FAIL')
    assert [v['workers'] for v in seen] == ([2, 2] if fault is None else [])
    assert (tmp_path/'out'/'engineering_preflight.json').exists()
    if fault is None:
        assert report['configurations'] == preflight.default_configurations(threads=12)
