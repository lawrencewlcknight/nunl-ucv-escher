"""Qualification checks deployment, immutable ranges and common postflop play."""
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hunl_escher import preflop_search_preflight as preflight


def measurements():
    result = []
    for phase, specs in (('production', preflight.POSITIONS), ('shared_parity', preflight.SHARED_POSITIONS)):
        records = []
        for worker in range(2):
            for spec in specs:
                for arm in preflight.ARMS:
                    pre = phase == 'production'
                    searched = arm == 'preflop' if pre else spec['street'] == 2
                    prior = {1:.3, 4:.7}
                    probs = {1:.4, 4:.6} if searched else prior.copy()
                    diag = dict(searched_decisions=int(searched))
                    if pre and arm == 'preflop':
                        diag.update(preflop_searched_decisions=1, preflop_actual_class_updates=32,
                            preflop_actual_class_ess=16., preflop_completed_batches=64,
                            preflop_stability_checks=8, preflop_rollout_peak_active_workers=10,
                            preflop_rollout_worker_tasks=20, preflop_rollout_worker_cpu_seconds=50.)
                    elif not pre and spec['street'] == 1:
                        diag.update(flop_completed_batches=preflight.FLOP_PARITY_BATCHES, flop_fallback_decisions=1)
                    elif not pre:
                        diag['late_completed_iterations'] = preflight.LATE_PARITY_ITERATIONS
                    records.append(dict(worker_id=worker, position=spec['name'], street=spec['street'],
                        arm=arm, cpu_affinity=list(range(12*worker, 12*(worker+1))), wall_seconds=59.5,
                        diagnostics=diag, probabilities=probs, frozen_blueprint_probabilities=prior,
                        deployed_search_mixture=.2 if searched else 0.,
                        immutable_actual_commit_verified=True, exact_combo_likelihood_verified=True,
                        observed_action_immutable_verified=True, all_hand_commit_available=searched,
                        committed_private_combinations=1326 if searched else 0,
                        compatible_private_combinations=1326 if pre else 1176,
                        branch_certificate=dict(support_passed=True, stability_passed=True,
                            coverage_min=.8, ess_min=6., tv_max=.05,
                            branches=[dict(supported_mass=.8, stability_ready=True, strategy_tv=.05)])))
        result.append(dict(phase=phase, records=records, workers=2, threads=12,
            workers_stopped=True, rollout_cleanup_verified=True))
    return result


def test_fixed_roots_require_actual_preflop_search_and_unchanged_shared_streets():
    result = preflight.assess_measurements(measurements())
    assert result['status'] == 'PASS'
    assert result['selected_layout'] == dict(workers=2, threads=12)
    assert result['accepted_fixed_preflops_by_worker'] == {'0':4, '1':4}
    assert len(result['shared_street_parity']) == 6
    assert all(row['max_action_difference'] == 0 for row in result['shared_street_parity'])
    assert result['score_dependent_gate'] is False and result['performance_gate'] is False


@pytest.mark.parametrize('defect', [
    'missing_phase', 'duplicate_phase', 'missing_case', 'duplicate_case', 'wrong_position',
    'wrong_street', 'wrong_arm', 'wrong_layout', 'wrong_threads', 'overlap', 'affinity',
    'affinity_changed', 'workers_alive', 'children_alive', 'worker_error', 'deadline',
    'nan_time', 'negative_time', 'missing_time', 'commit', 'exact_combo', 'observed',
    'finalization', 'nonfinite', 'pending', 'bad_mix', 'negative_mix', 'nan_mix',
    'control_search', 'control_probability', 'fallback', 'no_actual_search', 'too_much_search',
    'partial_combo_commit', 'no_combo_commit', 'missing_combo_support', 'few_batches',
    'few_class_updates', 'few_ess', 'few_stability', 'support_failed', 'stability_failed',
    'coverage', 'nan_ess', 'unstable', 'missing_branches', 'bad_branch', 'branch_support',
    'branch_stability', 'branch_tv', 'no_parallel_tasks', 'no_parallel_cpus', 'one_process',
    'parity', 'parity_work', 'parity_flop_work', 'parity_admission', 'parity_mixture',
    'postflop_preflop_search',
])
def test_invalid_evidence_fails_closed(defect):
    data = measurements()
    pre = data[0]['records'][0]
    control = data[0]['records'][1]
    shared = data[1]['records'][0]
    cert = pre['branch_certificate']
    d = pre['diagnostics']
    if defect == 'missing_phase': data.pop()
    elif defect == 'duplicate_phase': data[1]['phase'] = 'production'
    elif defect == 'missing_case': data[0]['records'].pop()
    elif defect == 'duplicate_case': data[0]['records'][-1] = deepcopy(pre)
    elif defect == 'wrong_position': pre['position'] = 'unknown'
    elif defect == 'wrong_street': pre['street'] = 1
    elif defect == 'wrong_arm': pre['arm'] = 'unknown'
    elif defect == 'wrong_layout': data[0]['workers'] = 1
    elif defect == 'wrong_threads': data[0]['threads'] = 16
    elif defect == 'overlap':
        for row in data[0]['records']: row['cpu_affinity'] = list(range(12))
    elif defect == 'affinity': pre['cpu_affinity'] = list(range(11))
    elif defect == 'affinity_changed': pre['cpu_affinity'] = list(range(100,112))
    elif defect == 'workers_alive': data[0]['workers_stopped'] = False
    elif defect == 'children_alive': data[0]['rollout_cleanup_verified'] = False
    elif defect == 'worker_error': data[0]['error'] = 'allocation failed'
    elif defect == 'deadline': pre['wall_seconds'] = 60.251
    elif defect == 'nan_time': pre['wall_seconds'] = math.nan
    elif defect == 'negative_time': pre['wall_seconds'] = -1
    elif defect == 'missing_time': pre.pop('wall_seconds')
    elif defect == 'commit': pre['immutable_actual_commit_verified'] = False
    elif defect == 'exact_combo': pre['exact_combo_likelihood_verified'] = False
    elif defect == 'observed': pre['observed_action_immutable_verified'] = False
    elif defect == 'finalization': d['stop_finalization_time_limit'] = 1
    elif defect == 'nonfinite': d['late_rejected_nonfinite'] = 1
    elif defect == 'pending': d['preflop_backend_pending_minibatch'] = 1
    elif defect == 'bad_mix': pre['deployed_search_mixture'] = 1.1
    elif defect == 'negative_mix': pre['deployed_search_mixture'] = -.1
    elif defect == 'nan_mix': pre['deployed_search_mixture'] = math.nan
    elif defect == 'control_search': control['diagnostics']['searched_decisions'] = 1
    elif defect == 'control_probability': control['probabilities'] = {1:.31,4:.69}
    elif defect == 'fallback': d['preflop_fallback_decisions'] = 1
    elif defect == 'no_actual_search': d['preflop_searched_decisions'] = 0
    elif defect == 'too_much_search': pre['deployed_search_mixture'] = .99
    elif defect == 'partial_combo_commit': pre['committed_private_combinations'] = 169
    elif defect == 'no_combo_commit': pre['all_hand_commit_available'] = False
    elif defect == 'missing_combo_support': pre['compatible_private_combinations'] = 169
    elif defect == 'few_batches': d['preflop_completed_batches'] = 1
    elif defect == 'few_class_updates': d['preflop_actual_class_updates'] = 1
    elif defect == 'few_ess': d['preflop_actual_class_ess'] = 1
    elif defect == 'few_stability': d['preflop_stability_checks'] = 1
    elif defect == 'support_failed': cert['support_passed'] = False
    elif defect == 'stability_failed': cert['stability_passed'] = False
    elif defect == 'coverage': cert['coverage_min'] = .1
    elif defect == 'nan_ess': cert['ess_min'] = math.nan
    elif defect == 'unstable': cert['tv_max'] = .8
    elif defect == 'missing_branches': cert['branches'] = []
    elif defect == 'bad_branch': cert['branches'] = [None]
    elif defect == 'branch_support': cert['branches'][0]['supported_mass'] = .1
    elif defect == 'branch_stability': cert['branches'][0]['stability_ready'] = False
    elif defect == 'branch_tv': cert['branches'][0]['strategy_tv'] = .8
    elif defect in ('no_parallel_tasks','no_parallel_cpus','one_process'):
        key = dict(no_parallel_tasks='preflop_rollout_worker_tasks', no_parallel_cpus='preflop_rollout_worker_cpu_seconds',
                   one_process='preflop_rollout_peak_active_workers')[defect]
        for row in data[0]['records']: row['diagnostics'][key] = 1 if defect == 'one_process' else 0
    elif defect == 'parity': shared['probabilities'] = {1:.2,4:.8}
    elif defect == 'parity_work': data[1]['records'][2]['diagnostics']['late_completed_iterations'] = 63
    elif defect == 'parity_flop_work': shared['diagnostics']['flop_completed_batches'] = 7
    elif defect == 'parity_admission': shared['diagnostics']['flop_searched_decisions'] = 1
    elif defect == 'parity_mixture': shared['deployed_search_mixture'] = .1
    elif defect == 'postflop_preflop_search': shared['diagnostics']['preflop_searched_decisions'] = 1
    result = preflight.assess_measurements(data)
    assert result['status'] == 'FAIL', defect
    assert result['failures'] and result['selected_layout'] is None and not result['admission_gate_passed']


def test_control_comparison_normalizes_only_reference_with_previous_cloud_roundoff():
    data = measurements()
    original = {1:0.6502546668052673, 2:0.19566981494426727, 4:0.09326171875,
                5:0.060499291867017746, 6:0.0003145993105135858}
    from hunl_escher.modicum import normalise
    for row in data[0]['records']:
        if row['arm'] == 'balanced_flop':
            row['frozen_blueprint_probabilities'] = {str(a):p for a,p in original.items()}
            row['probabilities'] = normalise(original)
    unchanged = deepcopy(data)
    assert preflight.assess_measurements(data)['status'] == 'PASS'
    assert data == unchanged
    data[0]['records'][1]['probabilities'] = original
    assert preflight.assess_measurements(data)['status'] == 'FAIL'


def test_no_score_or_historical_speed_gate():
    data = measurements()
    expected = preflight.assess_measurements(data)
    for phase in data:
        for row in phase['records']:
            row['bb100'] = -100000
            row['historical_throughput_ratio'] = .001
    assert preflight.assess_measurements(data) == expected


def test_fixed_opening_contexts_and_shared_boards_are_legal():
    from hunl_escher.game import load_hunl_game
    game = load_hunl_game()
    histories, pots = [], []
    for spec in (*preflight.POSITIONS, *preflight.SHARED_POSITIONS):
        state = preflight.fixed_position(game, spec)
        assert state.decision_view().street == spec['street']
        assert len(state._cards) == len(set(state._cards))
        if spec['street'] == 0:
            histories.append(state._public_history)
            pots.append(state.decision_view().pot)
    assert len(set(histories)) == 4 and pots == sorted(pots)


def test_exact_commit_validation_rejects_retrospective_changes():
    from hunl_escher.advanced_search import CommittedBeliefs
    from hunl_escher.game import load_hunl_game
    from hunl_escher.modicum import HANDS, HAND_INDEX, BlueprintOracle
    game = load_hunl_game()
    state = preflight.fixed_position(game, preflight.POSITIONS[0])
    view = state.decision_view()
    row = {a:1/sum(view.legal_mask) for a,legal in enumerate(view.legal_mask) if legal}
    blueprint = SimpleNamespace(action_probabilities_from_view=lambda view:row.copy())
    beliefs = CommittedBeliefs(game, BlueprintOracle(blueprint, 10000), .1)
    rows = {i:row.copy() for i in range(len(HANDS))}
    beliefs.commit_rows(view, rows, row)
    policy = SimpleNamespace(last_rows=rows, beliefs=beliefs)
    record = preflight._verify_commit(policy, state, row)
    assert record['committed_private_combinations'] == 1326
    assert record['observed_action_immutable_verified'] is True
    with pytest.raises(ValueError, match='observed action'):
        beliefs.commit_rows(view, rows, row)


@pytest.mark.parametrize('budget', [0,-1,2701,float('nan'),float('inf')])
def test_budget_checked_before_any_checkpoint_or_artifact_read(tmp_path, budget):
    with pytest.raises(ValueError):
        preflight.run_preflight(tmp_path/'missing',tmp_path/'out',max_seconds=budget)


@pytest.mark.parametrize('bad_row', [None, {}, {1:float('nan'),4:.6}, {1:-.1,4:1.1}, {1:.4,4:.5}])
def test_missing_or_invalid_played_probability_evidence_rejected(bad_row):
    data = measurements()
    data[0]['records'][0]['probabilities'] = bad_row
    assert preflight.assess_measurements(data)['status'] == 'FAIL'


@pytest.mark.parametrize('fault', [None, 'artifact', 'artifact_changed', 'backend', 'balanced_adapter',
    'preflop_adapter', 'preflop_children', 'cancel', 'sequential', 'children', 'production'])
def test_orchestration_revalidates_frozen_preparation_and_all_adapter_gates(tmp_path, monkeypatch, fault):
    import sys
    from hunl_escher.checkpointing import sha256_file
    checkpoint = tmp_path/'checkpoint'
    checkpoint.write_bytes(b'fixed checkpoint')
    artifact = tmp_path/'prepared'
    artifact.mkdir()
    (artifact/'manifest.json').write_text('{"fixture":true}')
    calls = []
    def validate(directory, checkpoint_hash=None, expected_manifest_sha256=None):
        calls.append((directory, checkpoint_hash, expected_manifest_sha256))
        assert str(directory) == str(artifact)
        assert checkpoint_hash == sha256_file(checkpoint)
        if fault == 'artifact' or (fault == 'artifact_changed' and len(calls)>1):
            raise ValueError('artifact does not match frozen identity')
        return {'status':'PASS', 'admission_gate_passed':True}
    monkeypatch.setitem(sys.modules, 'hunl_escher.preflop_preparation', SimpleNamespace(validate_artifact=validate))
    monkeypatch.setattr(preflight, 'allocate_cpu_sets', lambda workers, threads:
        [list(range(i*threads,(i+1)*threads)) for i in range(workers)])
    backend = dict(workers_stopped=fault!='children',
        backends={name:dict(verification=dict(status='FAILED' if fault=='backend' else 'VERIFIED'))
                  for name in ('combined','flop')},
        adapter_validation=dict(status='FAILED' if fault=='balanced_adapter' else 'VERIFIED', workers_stopped=True),
        preflop_adapter_validation=dict(status='FAILED' if fault=='preflop_adapter' else 'VERIFIED',
            checks=dict(workers_stopped=fault!='preflop_children')),
        deadline_validation=dict(status='FAILED' if fault=='cancel' else 'VERIFIED'),
        sequential_belief_validation=dict(status='FAILED' if fault=='sequential' else 'VERIFIED'))
    monkeypatch.setattr(preflight, '_verify_backends', lambda *args:backend)
    seen = []
    def measure(*args, **kwargs):
        seen.append(kwargs['phase'])
        result = next(m for m in measurements() if m['phase']==kwargs['phase'])
        if fault == 'production' and kwargs['phase']=='production':
            result['error'] = 'measurement failed'
        return result
    monkeypatch.setattr(preflight, '_measure', measure)
    report = preflight.run_preflight(checkpoint, tmp_path/'output', artifact_directory=str(artifact))
    assert report['status'] == ('PASS' if fault is None else 'FAIL')
    assert report['admission_gate_passed'] == (fault is None)
    if fault is None:
        assert seen == ['production','shared_parity']
        assert len(calls) == 2
        assert calls[1][2] == sha256_file(artifact/'manifest.json')
        assert report['configurations'] == preflight.default_configurations(artifact_directory=str(artifact))
        assert report['artifact_manifest_sha256'] == calls[1][2]
    elif fault == 'artifact_changed':
        assert seen == ['production','shared_parity'] and len(calls)==2
        assert 'configurations' not in report
    elif fault == 'production':
        assert seen == ['production']
    else:
        assert seen == []
    assert (tmp_path/'output'/'engineering_preflight.json').is_file()
    with pytest.raises(FileExistsError):
        preflight.run_preflight(checkpoint, tmp_path/'output', artifact_directory=str(artifact))


@pytest.mark.parametrize('fault', [None, 'search_used', 'row_mass', 'pending', 'disposition'])
def test_expired_real_policy_boundary_requires_clean_blueprint_commit(tmp_path, monkeypatch, fault):
    from hunl_escher import checkpointing
    from hunl_escher.advanced_search import CommittedBeliefs
    from hunl_escher.game import load_hunl_game
    from hunl_escher.modicum import BlueprintOracle
    game = load_hunl_game()
    blueprint = SimpleNamespace(action_probabilities_from_view=lambda v:
        {a:1/sum(v.legal_mask) for a,legal in enumerate(v.legal_mask) if legal})
    monkeypatch.setattr(checkpointing, 'load_checkpoint_payload', lambda p:{'game':{'action_menu':game.action_menu}})
    monkeypatch.setattr(checkpointing, 'LoadedHUNLPolicy', lambda *args:blueprint)
    def factory(arm, game, loaded, config, seed):
        beliefs = CommittedBeliefs(game, BlueprintOracle(blueprint, 10000), .1)
        def act(view, *, decision_deadline):
            assert decision_deadline < preflight.time.monotonic()
            row = blueprint.action_probabilities_from_view(view)
            if fault == 'row_mass': row = {a:p*.99 for a,p in row.items()}
            beliefs.commit_rows(view, None, row)
            return row
        diag = dict(preflop_fallback_decisions=0 if fault=='disposition' else 1)
        if fault == 'search_used': diag['preflop_searched_decisions'] = 1
        if fault == 'pending': diag['preflop_backend_pending_minibatch'] = 1
        return SimpleNamespace(action_probabilities_from_view=act, last_rows=None,
            beliefs=beliefs, diagnostics=lambda:diag, close=lambda:None)
    monkeypatch.setattr(preflight, 'search_factory', factory)
    if fault is None:
        result = preflight.verify_expired_decision(tmp_path/'checkpoint', preflight.default_configurations())
        assert result['status']=='VERIFIED' and result['expired_decision_deployed_normalized_P368']
    else:
        with pytest.raises(AssertionError, match='cleanly fall back'):
            preflight.verify_expired_decision(tmp_path/'checkpoint', preflight.default_configurations())


def prepared_measurements():
    data = measurements()
    for row in data[0]['records']:
        if row['arm'] != 'preflop':
            continue
        row['artifact_manifest_sha256'] = 'f'*64
        row['branch_certificate'].update(source='prepared_exact_belief', exact_belief_match=True,
            artifact_manifest_sha256='f'*64, completed_batches=64)
        row['diagnostics'].update(preflop_reused_certified_search=1,
            preflop_preparation_completed_batches=64, preflop_completed_batches=0,
            preflop_stability_checks=0, preflop_rollout_peak_active_workers=0,
            preflop_rollout_worker_tasks=0, preflop_rollout_worker_cpu_seconds=0.)
    return data


def test_certified_exact_belief_reuse_is_not_counted_as_live_sampling():
    data = prepared_measurements()
    result = preflight.assess_measurements(data, artifact_manifest_sha256='f'*64)
    assert result['status'] == 'PASS'
    assert result['accepted_fixed_preflops_by_worker'] == {'0':4,'1':4}
    assert all(r['diagnostics']['preflop_completed_batches'] == 0
               for r in data[0]['records'] if r['arm']=='preflop')


@pytest.mark.parametrize('defect', ['different_manifest', 'missing_manifest', 'malformed_manifest',
    'certificate_manifest', 'no_exact_belief', 'wrong_source', 'missing_reuse_counter',
    'different_offline_counts', 'too_few_offline_counts', 'false_live_counts', 'unsupported_class',
    'unstable_saved_branch', 'fresh_case_without_parallelwork'])
def test_prepared_reuse_does_not_bypass_identity_support_or_counting(defect):
    data = prepared_measurements()
    row = data[0]['records'][0]
    d, c = row['diagnostics'], row['branch_certificate']
    if defect == 'different_manifest':
        row['artifact_manifest_sha256'] = c['artifact_manifest_sha256'] = 'a'*64
    elif defect == 'missing_manifest': row.pop('artifact_manifest_sha256')
    elif defect == 'malformed_manifest': row['artifact_manifest_sha256'] = c['artifact_manifest_sha256'] = 'z'*64
    elif defect == 'certificate_manifest': c['artifact_manifest_sha256'] = 'a'*64
    elif defect == 'no_exact_belief': c['exact_belief_match'] = False
    elif defect == 'wrong_source': c['source'] = 'approximate_belief'
    elif defect == 'missing_reuse_counter': d['preflop_reused_certified_search'] = 0
    elif defect == 'different_offline_counts': d['preflop_preparation_completed_batches'] = 100
    elif defect == 'too_few_offline_counts': d['preflop_preparation_completed_batches'] = c['completed_batches'] = 1
    elif defect == 'false_live_counts': d['preflop_completed_batches'] = 64
    elif defect == 'unsupported_class': d['preflop_actual_class_ess'] = 1.
    elif defect == 'unstable_saved_branch': c['branches'][0]['strategy_tv'] = 1.
    elif defect == 'fresh_case_without_parallelwork':
        c.pop('source')
        d.update(preflop_reused_certified_search=0, preflop_completed_batches=64, preflop_stability_checks=8)
    assert preflight.assess_measurements(data, artifact_manifest_sha256='f'*64)['status'] == 'FAIL'


def sequential_policy_fixture():
    """Real engine, policy, beliefs and artifact matching; no sampled live solve."""
    from hunl_escher.advanced_search import CommittedBeliefs
    from hunl_escher.game import load_hunl_game
    from hunl_escher.modicum import HANDS, BlueprintOracle
    from hunl_escher.preflop_artifacts import FrozenArtifacts, public_key
    from hunl_escher.preflop_search import PreflopSearchConfig, PreflopSearchPolicy
    game = load_hunl_game()
    blueprint = SimpleNamespace(action_probabilities_from_view=lambda v:
        {a:1/sum(v.legal_mask) for a,legal in enumerate(v.legal_mask) if legal})
    artifacts = FrozenArtifacts.__new__(FrozenArtifacts)
    artifacts.priors, artifacts.payoffs = {}, {}
    artifacts.manifest_sha256 = 'a'*64
    for spec in (preflight.POSITIONS[0], preflight.POSITIONS[3]):
        view = preflight.fixed_position(game,spec).decision_view()
        beliefs = CommittedBeliefs(game,BlueprintOracle(blueprint,10000),.1)
        _, reach = beliefs.at(view)
        legal = [a for a,yes in enumerate(view.legal_mask) if yes]
        strategy = np.zeros((169,len(legal)))
        for bucket in range(169):
            pot_probability = .05+.9*bucket/168
            strategy[bucket] = (1-pot_probability)/(len(legal)-1)
            strategy[bucket,legal.index(view.action_menu.index('pot'))] = pot_probability
        solution = dict(revision=1, actor=view.actor, actions=legal, legal_actions=legal,
            reach=reach.tolist(), strategy=strategy.tolist(), completed_batches=64,
            root_updates=[64]*169,root_ess=[32.]*169,root_tv=[0.]*169,
            certificate=dict(support_passed=True,stability_passed=True,coverage_min=1.,ess_min=32.,tv_max=0.,
                branches=[dict(supported_mass=1.,strategy_tv=0.,stability_ready=True)]))
        artifacts.priors[public_key(view.public_history)] = dict(certified_solution=solution)
    policy = PreflopSearchPolicy(game,blueprint,PreflopSearchConfig(),preparation_cells=object())
    policy.artifacts = artifacts
    return game, policy


def test_sequential_candidate_opening_invalidates_isolated_reraised_reuse():
    game, policy = sequential_policy_fixture()
    try:
        record = preflight._verify_sequential_policy(policy,game)
        assert record['status']=='VERIFIED'
        assert record['path']==['pot','pot']
        assert record['sequential_exact_belief_max_difference']>1e-12
        assert record['changed_belief_reuse_rejected']
        assert record['opening_likelihood_immutable']
        assert record['later_expired_decision_used_P368']
        assert record['additional_live_solves']==0
        assert policy.diagnostics()['preflop_reused_certified_search']==1
        assert policy.diagnostics().get('preflop_completed_batches',0)==0
        assert policy.diagnostics()['preflop_fallback_decisions']==1
    finally:
        policy.close()


@pytest.mark.parametrize('defect',['unsafe_reuse','rewritten_likelihood','missing_opening','missing_reraised','unchanged_range'])
def test_sequential_history_verification_rejects_inconsistent_reuse(defect):
    from hunl_escher.modicum import public_context
    from hunl_escher.preflop_artifacts import public_key
    game, policy = sequential_policy_fixture()
    opening = preflight.fixed_position(game,preflight.POSITIONS[0]).decision_view()
    reraised = preflight.fixed_position(game,preflight.POSITIONS[3]).decision_view()
    if defect=='unsafe_reuse':
        original = policy.artifacts.matching_solution
        policy.artifacts.matching_solution = lambda view,reach: (
            policy.artifacts.priors[public_key(reraised.public_history)]['certified_solution']
            if view.public_history==reraised.public_history else original(view,reach))
    elif defect=='rewritten_likelihood':
        original = policy.beliefs.likelihood
        def unsafe(view,native):
            values=original(view,native)
            if view.public_history==opening.public_history and public_context(view) in policy.beliefs.observed_policies:
                return values*.99
            return values
        policy.beliefs.likelihood=unsafe
    elif defect=='missing_opening':
        del policy.artifacts.priors[public_key(opening.public_history)]
    elif defect=='missing_reraised':
        del policy.artifacts.priors[public_key(reraised.public_history)]
    elif defect=='unchanged_range':
        solution=policy.artifacts.priors[public_key(opening.public_history)]['certified_solution']
        solution['strategy']=np.full((169,len(solution['actions'])),1/len(solution['actions'])).tolist()
    try:
        with pytest.raises(AssertionError):
            preflight._verify_sequential_policy(policy,game)
    finally:
        policy.close()
