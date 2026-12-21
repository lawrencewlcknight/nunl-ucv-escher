"""Full-action coverage, immutable commitment and bounded qualification."""
from copy import deepcopy
import math

import pytest

from hunl_escher import expanded_tree_preflight as preflight


def measurements():
    allocations = [list(range(12*w, 12*(w+1))) for w in range(2)]
    result = []
    for phase, specs in preflight.PHASE_SPECS.items():
        rows = []
        for worker in range(2):
            for spec in specs:
                street = spec['street']
                for arm in preflight.ARMS:
                    applied = phase == 'production' and street >= 2
                    rounds = (64 if arm == 'expanded_tree' else 128) if applied else 0
                    native = {}
                    if applied and street == 2:
                        native.update(completed_full_sweeps=rounds,
                            turn_board_counts={str(c): rounds for c in range(52) if c not in spec['board'][:4]},
                            completed_card_evaluations=48*rounds, completed_seat_evaluations=96*rounds)
                    if applied and arm == 'expanded_tree':
                        native.update(expanded_tree_covered_decision_nodes=10,
                            expanded_tree_covered_hand_rows=12000, expanded_tree_covered_action_cells=60000,
                            expanded_tree_complete_action_coverage=True,
                            expanded_tree_learning_coverage_valid=True, expanded_tree_completed_update_rounds=rounds)
                    rows.append(dict(worker_id=worker, position=spec['name'], street=street,
                        phase=phase, arm=arm, threads=12, cpu_affinity=allocations[worker],
                        decision_allowance_seconds=preflight.DECISION_SECONDS_BY_ARM[arm],
                        hard_guard_seconds=preflight.HARD_DECISION_SECONDS_BY_ARM[arm],
                        process_peak_rss_bytes=24 * 1024**3,
                        wall_seconds=59. if applied else .1, cpu_seconds=200. if applied else .1,
                        immutable_actual_commit_verified=True, all_hand_commit_available=applied,
                        full_hand_mixture_verified=applied, blueprint_fallback_verified=not applied,
                        search_applied=applied, deployed_search_mixture=rounds/(rounds+64.) if applied else 0.,
                        diagnostics={f'street_{street}_searched': int(applied), 'late_completed_iterations': rounds},
                        solver_diagnostics=native, probabilities={1:1.}, position_sha256='a'*64,
                        compatible_private_rows_verified=math.comb(52-len(spec['board'][:street+2]),2) if applied else 0,
                        legal_root_actions=[1,2,3,4,5,6],
                        searched_root_actions=[1,2,3,4,5,6] if arm=='expanded_tree' else [1,3,4,6],
                        omitted_root_blueprint_mass=0. if arm=='expanded_tree' else .2))
        result.append(dict(phase=phase, workers=2, threads=12, records=rows, workers_stopped=True, error=None))
    return result, allocations


def test_slower_candidate_is_valid_and_layout_does_not_change():
    rows, allocations = measurements()
    report = preflight.assess_measurements(rows, allocations)
    assert report['status']=='PASS', report['failures']
    assert report['selected_layout']==dict(workers=2,threads=12)
    assert not report['throughput_gate_enabled'] and not report['layout_selection_enabled']
    assert not report['score_dependent_gate']


@pytest.mark.parametrize('change',[
    lambda rows,c: rows.pop(),
    lambda rows,c: rows[0]['records'].pop(),
    lambda rows,c: rows[0].update(workers_stopped=False),
    lambda rows,c: c.__setitem__(1,c[0]),
    lambda rows,c: rows[0]['records'][0].update(deployed_search_mixture=.875),
    lambda rows,c: rows[0]['records'][0].update(immutable_actual_commit_verified=False),
    lambda rows,c: rows[0]['records'][0].update(full_hand_mixture_verified=False),
    lambda rows,c: rows[0]['records'][0].update(compatible_private_rows_verified=100),
    lambda rows,c: rows[0]['records'][0].update(searched_root_actions=[1,3,4,6]),
    lambda rows,c: rows[0]['records'][0].update(omitted_root_blueprint_mass=.1),
    lambda rows,c: rows[0]['records'][0]['solver_diagnostics'].update(expanded_tree_learning_coverage_valid=False),
    lambda rows,c: rows[0]['records'][0]['solver_diagnostics'].update(expanded_tree_completed_update_rounds=63),
    lambda rows,c: rows[0]['records'][0]['solver_diagnostics'].update(completed_card_evaluations=47*64),
    lambda rows,c: rows[0]['records'][0].update(wall_seconds=300.26),
    lambda rows,c: rows[0]['records'][1].update(wall_seconds=60.26),
    lambda rows,c: rows[0]['records'][0].update(hard_guard_seconds=75.),
    lambda rows,c: rows[0]['records'][1].update(hard_guard_seconds=330.),
    lambda rows,c: rows[0]['records'][0].update(process_peak_rss_bytes=90*1024**3),
    lambda rows,c: rows[0]['records'][0]['diagnostics'].update(stop_finalization_time_limit=1),
    lambda rows,c: rows[1]['records'][0].update(blueprint_fallback_verified=False),
    lambda rows,c: rows[1]['records'][0].update(probabilities={0:1.}),
])
def test_incomplete_coverage_deadline_or_commitment_proof_fails(change):
    rows,allocations=measurements()
    change(rows,allocations)
    report=preflight.assess_measurements(rows,allocations)
    assert report['status']=='FAIL' and report['selected_layout'] is None


def test_clean_fallback_allowed_but_an_all_fallback_candidate_is_not_qualified():
    rows,allocations=measurements()
    row=rows[0]['records'][0]
    row.update(search_applied=False, blueprint_fallback_verified=True, deployed_search_mixture=0.,
               diagnostics={'late_completed_iterations':32})
    assert preflight.assess_measurements(rows,allocations)['status']=='PASS'
    for row in rows[0]['records']:
        if row['arm']=='expanded_tree' and row['street']==2:
            row.update(search_applied=False,blueprint_fallback_verified=True,deployed_search_mixture=0.,
                       diagnostics={'late_completed_iterations':32})
    report=preflight.assess_measurements(rows,allocations)
    assert report['status']=='FAIL'
    assert any('at least one complete turn' in item for item in report['failures'])


@pytest.mark.parametrize('seconds',[0.,10.,float('nan'),7201.])
def test_preflight_budget_is_bounded(seconds,tmp_path):
    with pytest.raises(ValueError): preflight.run_preflight('unused',tmp_path,max_seconds=seconds)


def test_existing_evidence_is_not_overwritten(tmp_path):
    (tmp_path/'engineering_preflight.json').write_text('{}')
    with pytest.raises(FileExistsError): preflight.run_preflight('unused',tmp_path)


def test_preflight_pins_configuration_and_requires_native_verification(monkeypatch,tmp_path):
    rows,allocations=measurements()
    monkeypatch.setattr(preflight,'allocate_cpu_sets',lambda *a: allocations)
    calls=[]
    def measure(checkpoint,configs,**options):
        calls.append(options)
        if options['phase']=='backend':
            return dict(workers_stopped=True,error=None,records=[dict(backends={arm:dict(verification=dict(status='VERIFIED')) for arm in preflight.ARMS})])
        return next(row for row in rows if row['phase']==options['phase'])
    monkeypatch.setattr(preflight,'_measure',measure)
    checkpoint=tmp_path/'P368.pkl'
    checkpoint.write_bytes(b'fixed fixture')
    result=preflight.run_preflight(checkpoint,tmp_path/'qualification')
    assert result['status']=='PASS',result
    assert result['configurations']==preflight.default_configurations()
    assert result['configurations']['combined']['seed']==20270101
    assert [call['phase'] for call in calls]==['backend','production','expired_deadline']
    assert (tmp_path/'qualification'/'engineering_preflight.json').exists()


def test_failed_backend_stops_before_scoring_checks(monkeypatch,tmp_path):
    rows,allocations=measurements()
    monkeypatch.setattr(preflight,'allocate_cpu_sets',lambda *a:allocations)
    calls=[]
    def measure(*a,**kw):
        calls.append(kw['phase'])
        return dict(workers_stopped=False,error='deadline',records=[])
    monkeypatch.setattr(preflight,'_measure',measure)
    checkpoint=tmp_path/'P368.pkl'; checkpoint.write_bytes(b'fixture')
    result=preflight.run_preflight(checkpoint,tmp_path/'qualification')
    assert result['status']=='FAIL' and not result['workers_stopped']
    assert calls==['backend']


def test_qualification_publication_does_not_block_scoring_in_same_directory(monkeypatch,tmp_path):
    from hunl_escher.expanded_tree_evaluate import evaluate_with_runner
    from test_expanded_tree_evaluate import Clock, Runner, row
    rows,allocations=measurements()
    monkeypatch.setattr(preflight,'allocate_cpu_sets',lambda *a:allocations)
    def measure(checkpoint,configs,**options):
        if options['phase']=='backend':
            return dict(workers_stopped=True,error=None,records=[dict(backends={arm:dict(verification=dict(status='VERIFIED')) for arm in preflight.ARMS})])
        return next(row for row in rows if row['phase']==options['phase'])
    monkeypatch.setattr(preflight,'_measure',measure)
    checkpoint=tmp_path/'P368.pkl'; checkpoint.write_bytes(b'fixture')
    output=tmp_path/'results'
    qualification=preflight.run_preflight(checkpoint,output)
    assert qualification['status']=='PASS'
    assert (output/'engineering_preflight.json').exists()
    assert not (output/'report.json').exists()
    clock=Clock()
    result=evaluate_with_runner(Runner(clock,[row(0),row(1)]),output,
        identity={},configurations=qualification['configurations'],qualification=qualification,clock=clock)
    assert result['status']=='COMPLETE_TIME_BUDGET'
    assert (output/'engineering_preflight.json').exists() and (output/'report.json').exists()


def test_raised_pot_fixture_changes_real_public_tree_without_changing_private_deal():
    from hunl_escher.game import load_hunl_game
    game=load_hunl_game()
    plain=preflight.fixed_position(game,preflight.BASE_POSITIONS[0]).decision_view()
    raised_spec=next(spec for spec in preflight.POSITIONS if spec['name']=='turn_raised_pot')
    raised=preflight.fixed_position(game,raised_spec).decision_view()
    assert raised.street==plain.street==2
    assert raised.pot > plain.pot
    assert raised.board_cards==plain.board_cards and raised.hole_cards==plain.hole_cards
    assert raised.public_history != plain.public_history
    # Identical fixture construction for both arms is independent of native solver work.
    assert preflight._digest(__import__('dataclasses').asdict(raised)) == preflight._digest(
        __import__('dataclasses').asdict(preflight.fixed_position(game,raised_spec).decision_view()))


def test_ninety_bb_turn_fixture_keeps_deal_and_production_solver_configuration():
    from hunl_escher.game import load_hunl_game
    game=load_hunl_game()
    specs={spec['name']:spec for spec in preflight.POSITIONS}
    assert {'turn_six_bb_high_spr','turn_raised_pot','turn_facing_bet_high_spr'} <= set(specs)
    spec=specs['turn_ninety_bb_large_pot']
    assert spec['opening_action_sequence']==('pot','pot','check_call','double_pot','check_call')
    plain=preflight.fixed_position(game,preflight.BASE_POSITIONS[0]).decision_view()
    raised=preflight.fixed_position(game,spec).decision_view()
    assert raised.street==2 and raised.pot==9000
    assert raised.board_cards==plain.board_cards and raised.hole_cards==plain.hole_cards
    assert raised.public_history!=plain.public_history
    configurations=preflight.default_configurations()
    for config in configurations.values():
        assert config['late_max_raises']==2
        assert config['late_min_iterations']==config['turn_min_iterations']==64
        assert config['batch_size']==48 and config['solver_threads']==12
        assert config['late_iterations']==1048576
        assert config['late_prior_iterations']==64
    candidate,control=(dict(configurations[arm]) for arm in preflight.ARMS)
    assert candidate.pop('max_decision_seconds')==300.
    assert control.pop('max_decision_seconds')==60.
    assert candidate.pop('max_memory_bytes')==32*1024**3
    assert control.pop('max_memory_bytes')==16*1024**3
    assert candidate==control


def test_valid_ninety_bb_turn_deployment_qualifies_with_other_turn_fallbacks():
    rows,allocations=measurements()
    for row in rows[0]['records']:
        if row['arm']=='expanded_tree' and row['street']==2 and row['position']!='turn_ninety_bb_large_pot':
            row.update(search_applied=False,blueprint_fallback_verified=True,deployed_search_mixture=0.,
                       diagnostics={'late_completed_iterations':32})
    report=preflight.assess_measurements(rows,allocations)
    assert report['status']=='PASS',report['failures']
    for row in rows[0]['records']:
        if row['arm']=='expanded_tree' and row['position']=='turn_ninety_bb_large_pot':
            row['diagnostics']['late_completed_iterations']=63
            row['solver_diagnostics']['expanded_tree_completed_update_rounds']=63
    report=preflight.assess_measurements(rows,allocations)
    assert report['status']=='FAIL'
    assert any('insufficient completed updates' in failure for failure in report['failures'])
