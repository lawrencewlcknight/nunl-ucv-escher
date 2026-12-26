"""Validity gates and descriptive throughput for both frozen agent variants."""
from copy import deepcopy
import pytest
from hunl_escher.sweep_slumbot_preflight import POSITIONS, assess_measurement, run_preflight


def fixture(variant='combined'):
    cpus = [list(range(12*w,12*(w+1))) for w in range(4)]
    records = []
    for worker in range(4):
        for spec in POSITIONS:
            n = 80
            records.append(dict(position=spec['name'],street=spec['street'],variant=variant,
                worker_id=worker,threads=12,cpu_affinity=cpus[worker],wall_seconds=59.,cpu_seconds=300.,
                immutable_actual_commit_verified=True,search_applied=True,blueprint_fallback_verified=False,
                deployed_search_mixture=n/(n+64),diagnostics=dict(searched_decisions=1,late_completed_iterations=n),
                solver_diagnostics=dict(threads_per_decision=12,native_peak_active_workers=12,
                    compiled_backend='cpp17_combined_resident_full48' if variant=='combined' else
                        'cpp17_coordinated_full48river' if spec['street']==2 else 'cpp17_parallel_full_range',
                    completed_full_sweeps=n,completed_card_evaluations=48*n,completed_seat_evaluations=96*n,
                    turn_distinct_boards=48,turn_board_counts={str(c):n for c in range(52) if c not in spec['board'][:4]})))
    return dict(workers=4,threads=12,workers_stopped=True,error=None,records=records),cpus


@pytest.mark.parametrize('variant',['combined','river_sweep'])
def test_original_variant_preflight_has_no_throughput_threshold(variant):
    measurement,cpus = fixture(variant)
    result = assess_measurement(measurement,cpus,variant=variant)
    assert result['status']=='PASS',result['failures']
    assert result['variant']==variant
    assert not result['throughput_gate_enabled']
    assert all(r['retention']<1 for r in result['resource_comparisons'].values())


@pytest.mark.parametrize('variant',['combined','river_sweep'])
def test_correct_p368_fallback_is_reported_without_blocking_slow_variant(variant):
    measurement,cpus = fixture(variant)
    row=measurement['records'][0]
    row.update(search_applied=False,blueprint_fallback_verified=True,deployed_search_mixture=0.)
    row['diagnostics'].update(searched_decisions=0,late_completed_iterations=10)
    native=row['solver_diagnostics']
    native.update(completed_full_sweeps=10,completed_card_evaluations=480,completed_seat_evaluations=960)
    native['turn_board_counts']={card:10 for card in native['turn_board_counts']}
    result=assess_measurement(measurement,cpus,variant=variant)
    assert result['status']=='PASS',result['failures']
    assert result['resource_comparisons'][row['position']]['supported_search_count']==3


@pytest.mark.parametrize('mutation',[
    lambda m,c:m['records'].pop(),
    lambda m,c:m.update(workers_stopped=False),
    lambda m,c:m.update(error='failed'),
    lambda m,c:m.update(threads=16),
    lambda m,c:m['records'][0].update(variant='river_sweep'),
    lambda m,c:m['records'][0].update(cpu_affinity=c[1]),
    lambda m,c:c.__setitem__(1,c[0]),
    lambda m,c:m['records'][0].update(wall_seconds=61.),
    lambda m,c:m['records'][0].update(cpu_seconds=float('nan')),
    lambda m,c:m['records'][0].update(immutable_actual_commit_verified=False),
    lambda m,c:m['records'][0].update(deployed_search_mixture=.875),
    lambda m,c:m['records'][0]['diagnostics'].update(searched_decisions=0),
    lambda m,c:m['records'][0]['diagnostics'].update(stop_finalization_time_limit=1),
    lambda m,c:m['records'][0]['solver_diagnostics'].update(native_peak_active_workers=13),
    lambda m,c:m['records'][0]['solver_diagnostics'].update(threads_per_decision=16),
    lambda m,c:m['records'][0]['solver_diagnostics'].update(compiled_backend='cpp17_card_parallel_resident_full48'),
    lambda m,c:m['records'][0]['solver_diagnostics'].update(completed_full_sweeps=1),
    lambda m,c:m['records'][0]['solver_diagnostics'].update(completed_card_evaluations=1),
])
def test_invalid_results_never_qualify_for_live_provider(mutation):
    measurement,cpus=fixture()
    mutation(measurement,cpus)
    result=assess_measurement(measurement,cpus,variant='combined')
    assert result['status']=='FAIL'
    assert result['failures']


def test_preflight_existing_evidence_is_never_overwritten(tmp_path):
    (tmp_path/'preflight.json').write_text('{}')
    with pytest.raises(FileExistsError):
        run_preflight('unused',tmp_path,variant='combined')


@pytest.mark.parametrize('variant',['combined','river_sweep'])
def test_preflight_budget_and_variant_are_validated_before_io(variant,tmp_path):
    for seconds in (0.,10.,float('nan'),1201.):
        with pytest.raises(ValueError):
            run_preflight('unused',tmp_path,variant=variant,max_seconds=seconds)


@pytest.mark.parametrize('variant',['combined','river_sweep'])
def test_fixture_and_production_search_seed_provenance_are_explicit(variant,tmp_path,monkeypatch):
    from hunl_escher import sweep_slumbot_preflight as preflight
    from hunl_escher.sweep_slumbot_config import search_configuration
    measurement,cpus=fixture(variant)
    checkpoint=tmp_path/'fixture.pkl'
    checkpoint.write_bytes(b'checkpoint fixture; no model loading')
    monkeypatch.setattr(preflight,'verify_tested_sources',lambda variant: {'status':'VERIFIED'})
    monkeypatch.setattr(preflight,'allocate_cpu_sets',lambda *_:cpus)
    observed={}

    def measure(checkpoint,configurations,**kwargs):
        observed.update(configurations=configurations,**kwargs)
        return measurement

    monkeypatch.setattr(preflight,'_measure',measure)
    result=run_preflight(checkpoint,tmp_path/'report',variant=variant)
    configuration=search_configuration(variant)
    assert result['status']=='PASS',result.get('failures')
    assert result['preflight_search_seed']==observed['seed']==preflight.PREFLIGHT_SEED
    assert result['production_search_seed']==configuration['seed']
    assert result['search_configuration']==observed['configurations'][variant]==configuration
    assert result['preflight_search_configuration']==dict(configuration,seed=preflight.PREFLIGHT_SEED)
