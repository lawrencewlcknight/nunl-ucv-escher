from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch
import hashlib
import json
import math
import copy
import time

import numpy as np
import pytest

from hunl_escher.advanced_search import hand_buckets
from hunl_escher.combined_balanced_flop_search import CombinedBalancedFlopConfig, CombinedBalancedFlopPolicy
from hunl_escher.game import load_hunl_game
from hunl_escher.preflop_search import PreflopSearchConfig, PreflopSearchPolicy
from hunl_escher.preflop_search_config import PREFLOP_DEFAULTS
from hunl_escher.preflop_artifacts import (
    FrozenArtifacts, PreparationCells, DebiasedContinuations, cell_descriptor,
    cell_key, corrected_payoff, public_key, digest, artifact_manifest, validate_solution)
from hunl_escher.modicum import HAND_INDEX


def initial(cards=(48, 49, 36, 33)):
    game = load_hunl_game()
    state = game.new_initial_state()
    for card in cards:
        state.apply_native_action(card)
    return state


def save_artifact(directory, *, priors=None, payoffs=None):
    for name, value in [('priors.json', priors or {}), ('payoffs.json', payoffs or {}), ('validation.json', {'status': 'PASS'})]:
        (directory / name).write_text(json.dumps(value))
    manifest = dict(revision=1, status='PASS', files={name: digest(directory/name)
        for name in ('priors.json', 'payoffs.json', 'validation.json')})
    (directory/'manifest.json').write_text(json.dumps(manifest))
    return directory


def test_runtime_defaults_match_stdlib_contract_and_postflop_control():
    config = asdict(PreflopSearchConfig())
    assert {key: config[key] for key in PREFLOP_DEFAULTS} == PREFLOP_DEFAULTS
    assert {k: v for k,v in config.items() if k not in PREFLOP_DEFAULTS} == asdict(CombinedBalancedFlopConfig())
    assert config['early_buckets'] == 16
    assert config['preflop_buckets'] == 169
    assert np.unique(hand_buckets(())).tolist() == list(range(169))


@pytest.mark.parametrize('kwargs', [dict(preflop_buckets=16), dict(preflop_samples_per_batch=True),
    dict(preflop_samples_per_batch=1025), dict(preflop_cache_audit_fraction=0),
    dict(preflop_cache_audit_fraction=float('nan')), dict(preflop_warm_start_weight=1.1),
    dict(preflop_max_nodes=100001), dict(preflop_finalize_seconds=-1), dict(preflop_cache_max_se_bb=float('inf'))])
def test_invalid_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        PreflopSearchConfig(**kwargs)


def test_scoring_requires_prepared_artifact():
    with pytest.raises(ValueError, match='preparation'):
        PreflopSearchPolicy(None, None)


def test_shared_streets_use_existing_implementation_and_unconsumed_rng():
    candidate = PreflopSearchPolicy(None, None, preparation_cells=PreparationCells())
    control = CombinedBalancedFlopPolicy(None, None)
    assert candidate.rng.getstate() == control.rng.getstate()
    assert candidate.flop_rng.getstate() == control.flop_rng.getstate()
    with patch.object(CombinedBalancedFlopPolicy, '_early', return_value=('unchanged', True)) as original:
        view = SimpleNamespace(street=1)
        assert candidate._early(view, None, None, None, 1) == ('unchanged', True)
        original.assert_called_once_with(view, None, None, None, 1)
    assert PreflopSearchPolicy._late is CombinedBalancedFlopPolicy._late


@pytest.mark.parametrize('mean,actual,q', [(0,100,.25), (199,-200,.25), (-78,4,1.), (42,42,.1)])
def test_randomized_residual_is_exactly_unbiased_for_any_cached_error(mean,actual,q):
    expectation = q*corrected_payoff(mean, actual, q, True)+(1-q)*corrected_payoff(mean, None, q, False)
    assert expectation == pytest.approx(actual)


def test_incomplete_residual_does_not_become_cached_value():
    with pytest.raises(ValueError):
        corrected_payoff(2., None, .25, True)
    with pytest.raises(ValueError):
        corrected_payoff(2., math.nan, .25, True)


def test_exact_cache_keys_preserve_opponent_suits_and_seat_identity():
    first = cell_descriptor(initial(), [1], (0,1))
    swapped_order = cell_descriptor(initial((49,48,33,36)), [1], (0,1))
    other_suits = cell_descriptor(initial((48,49,37,32)), [1], (0,1))
    other_seat = cell_descriptor(initial((36,33,48,49)), [1], (0,1))
    assert first == swapped_order
    assert cell_key(first) != cell_key(other_suits)
    assert cell_key(first) != cell_key(other_seat)
    assert cell_key(first) != cell_key(dict(first,choices=[1,0]))


def test_hash_selected_preparation_is_order_independent_and_does_not_use_payoffs():
    samples = [initial(),initial((0,1,4,5))]
    tree=SimpleNamespace(boundaries={0:(1,),1:(2,1)})
    requests=np.asarray([[s,b,c0,c1] for s in range(2) for b in range(2) for c0 in range(4) for c1 in range(4)])
    a,b=PreparationCells(5),PreparationCells(5)
    a.observe(samples,tree,requests)
    b.observe(samples,tree,requests[::-1])
    assert a.rows == b.rows and len(a.rows)==5


def test_artifact_modification_detected(tmp_path):
    save_artifact(tmp_path)
    artifact_manifest(tmp_path)
    (tmp_path/'payoffs.json').write_text('{"modified":true}')
    with pytest.raises(ValueError,match='changed'):
        artifact_manifest(tmp_path)


def test_warm_start_uses_public_history_and_changes_only_prior(tmp_path):
    state=initial()
    actions=state.legal_actions()
    n=len(actions)
    learned=np.zeros((169,n)); learned[:,0]=1
    prior=np.full((169,n),1/n)
    priors={public_key(state.decision_view().public_history):dict(actions=actions,strategy=learned.tolist())}
    artifact=FrozenArtifacts(save_artifact(tmp_path,priors=priors))
    tree=SimpleNamespace(nodes=[dict(kind='decision',actions=actions,children=[])] ,priors={0:prior.copy()})
    assert artifact.initialize(tree,state,weight=.5)==1
    np.testing.assert_allclose(tree.priors[0],.5*prior+.5*learned)
    assert not hasattr(tree,'regrets') and not hasattr(tree,'counts')


class FakeEvaluator:
    def __init__(self):
        self.tree=SimpleNamespace(boundaries={0:(1,)})
        self.last_estimates={}
        self.calls=[]
    def evaluate(self,samples,requests,*,nonce):
        self.calls.append((requests.copy(),nonce))
        self.last_estimates={tuple(key):dict(samples=2) for key in requests.tolist()}
        return np.full(len(requests),7.)


def test_uncached_or_unqualified_values_always_use_fresh_rollouts():
    state=initial(); evaluator=FakeEvaluator()
    artifacts=SimpleNamespace(payoffs={})
    wrapper=DebiasedContinuations(evaluator,artifacts,PreflopSearchConfig(),seed=9)
    requests=np.asarray([[0,0,0,0],[0,0,0,0]])
    np.testing.assert_array_equal(wrapper.evaluate([state],requests,nonce=4),[7.,7.])
    assert len(evaluator.calls[0][0])==1
    assert wrapper.cache_hits==0 and wrapper.cache_misses==1


def test_qualified_cached_residuals_refresh_across_batches():
    state=initial(); evaluator=FakeEvaluator()
    desc=cell_descriptor(state,(1,),(0,0))
    artifacts=SimpleNamespace(payoffs={cell_key(desc):dict(samples=1000,mean_bb=3.,se_bb=1.)})
    wrapper=DebiasedContinuations(evaluator,artifacts,PreflopSearchConfig(),seed=9)
    values=[wrapper.evaluate([state],np.asarray([[0,0,0,0]]),nonce=n)[0] for n in range(100)]
    assert set(values)=={3.,19.}
    assert 5 < len(evaluator.calls) < 60
    assert wrapper.cache_only_requests + wrapper.residual_checks == 100
    assert artifacts.payoffs[cell_key(desc)]['samples']==1000


def test_cache_request_validation():
    wrapper=DebiasedContinuations(FakeEvaluator(),SimpleNamespace(payoffs={}),PreflopSearchConfig(),seed=1)
    with pytest.raises(ValueError):
        wrapper.evaluate([initial()],np.asarray([[0.,0.,0.,0.]]),nonce=0)


def certified_solution(view):
    actions=[i for i, yes in enumerate(view.legal_mask) if yes]
    probabilities=np.zeros((169,len(actions))); probabilities[:,0]=1.
    return dict(revision=1, actor=view.actor, legal_actions=actions, actions=actions,
        strategy=probabilities.tolist(), reach=np.ones((2,1326)).tolist(), completed_batches=128,
        root_updates=[128]*169, root_ess=[64.]*169, root_tv=[.01]*169,
        certificate=dict(support_passed=True, stability_passed=True, coverage_min=.8,
            ess_min=7., tv_max=.01, branches=[dict(supported_mass=.8,
                strategy_tv=.01,stability_ready=True)]))


def artifact_with_solution(tmp_path, view, solution=None):
    solution=solution or certified_solution(view)
    priors={public_key(view.public_history):dict(actions=solution['actions'],
        strategy=solution['strategy'],certified_solution=solution)}
    return FrozenArtifacts(save_artifact(tmp_path,priors=priors))


def test_prepared_solution_requires_both_exact_combo_beliefs_and_public_context(tmp_path):
    view=initial().decision_view(); artifact=artifact_with_solution(tmp_path,view)
    reach=np.ones((2,1326))
    assert artifact.matching_solution(view,reach) is not None
    assert artifact.matching_solution(view,reach*np.array([[3.],[7.]])) is not None
    for seat in (0,1):
        changed=reach.copy(); changed[seat,17]*=1.1
        assert artifact.matching_solution(view,changed) is None
    from dataclasses import replace
    assert artifact.matching_solution(replace(view,actor=1-view.actor),reach) is None
    assert artifact.matching_solution(replace(view,public_history=(*view.public_history,1)),reach) is None
    assert artifact.matching_solution(replace(view,legal_mask=tuple(False for _ in view.legal_mask)),reach) is None


@pytest.mark.parametrize('mutation', [
    lambda s:s['certificate'].update(coverage_min=math.nan),
    lambda s:s['certificate'].update(tv_max=math.nan),
    lambda s:s['certificate']['branches'][0].update(supported_mass=math.nan),
    lambda s:s['certificate']['branches'][0].update(strategy_tv=math.inf),
    lambda s:s.update(completed_batches=15),
    lambda s:s.update(completed_batches=128.),
    lambda s:s['root_ess'].__setitem__(0,math.nan),
    lambda s:s['root_updates'].__setitem__(0,-1),
    lambda s:s['strategy'][0].__setitem__(0,.5),
    lambda s:s.update(actions=[]),
])
def test_malformed_prepared_certificates_cannot_authorize_play(mutation):
    solution=certified_solution(initial().decision_view())
    mutation(solution)
    with pytest.raises(ValueError): validate_solution(solution)


def test_certificate_accepts_floating_point_summation_roundoff():
    solution=certified_solution(initial().decision_view())
    solution['certificate']['branches'][0]['supported_mass']=1.000000000000001
    assert validate_solution(solution) is solution
    solution['certificate']['branches'][0]['supported_mass']=1.01
    with pytest.raises(ValueError): validate_solution(solution)


def test_prepared_reuse_preserves_all_holdings_and_separates_offline_work(tmp_path):
    view=initial().decision_view(); solution=certified_solution(view)
    labels=hand_buckets(())
    actual=HAND_INDEX[tuple(sorted(view.hole_cards))]
    unsupported=(int(labels[actual])+1)%169
    solution['root_updates'][unsupported]=0
    artifact=artifact_with_solution(tmp_path,view,solution)
    before=copy.deepcopy(artifact.priors)
    policy=PreflopSearchPolicy(None,None,preparation_cells=PreparationCells())
    policy.artifacts=artifact
    actions=solution['actions']; prior={a:1/len(actions) for a in actions}
    blueprint={i:prior.copy() for i in range(1326)}
    rows,accepted=policy._reuse_solution(view,solution,blueprint,time.monotonic()+5)
    assert accepted and len(rows)==1326
    assert policy.diagnostics().get('preflop_completed_batches',0)==0
    assert policy.diagnostics()['preflop_preparation_completed_batches']==128
    assert policy.last_preflop_certificate['source']=='prepared_exact_belief'
    for index,row in rows.items():
        assert sum(row.values())==pytest.approx(1.)
        if labels[index]==unsupported: assert row==pytest.approx(prior)
        else: assert row[actions[0]]>prior[actions[0]]
    assert artifact.priors==before


def test_changed_belief_dispatches_fresh_search_instead_of_old_certificate(tmp_path):
    view=initial().decision_view(); artifact=artifact_with_solution(tmp_path,view)
    policy=PreflopSearchPolicy(None,None,preparation_cells=PreparationCells())
    policy.artifacts=artifact
    changed=np.ones((2,1326)); changed[view.actor,2]=1.01
    with patch.object(policy,'_solve_preflop',return_value=('fresh',False)) as solve:
        assert policy._early(view,None,changed,None,5)==('fresh',False)
        solve.assert_called_once()
