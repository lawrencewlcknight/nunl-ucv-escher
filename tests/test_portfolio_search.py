from dataclasses import asdict
from types import SimpleNamespace
import time

import numpy as np
import pytest

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import HANDS, HAND_ARRAY, HAND_INDEX, public_context
from hunl_escher.persistent_search import PersistentSearchConfig, PersistentSearchPolicy, native_probabilities
from hunl_escher.portfolio_search import PortfolioSearchConfig, PortfolioSearchPolicy
from hunl_escher.range_search import RangeSearchLimit
from hunl_escher.search_cfr import SearchBudgetExpired


class Uniform:
    def action_probabilities_from_view(self, view):
        return {a: 1/sum(view.legal_mask) for a,l in enumerate(view.legal_mask) if l}


class Payoff:
    choices=(2,2)
    def factors(self, boundary):
        return (np.zeros((len(HANDS),2,1)),np.zeros((len(HANDS),2,1)))


def position(street=0):
    game=load_hunl_game()
    state=game.new_initial_state()
    for c in (0,1,48,49):
        state.apply_native_action(c)
    deck=iter((12,17,22,27,32))
    while state.is_chance_node() or state.decision_view().street < street:
        state.apply_native_action(next(deck) if state.is_chance_node() else 1)
    return state


def policy(state, **kw):
    return PortfolioSearchPolicy(state.get_game(), Uniform(), SimpleNamespace(sizes=(2,2)),
                                 Payoff(),PortfolioSearchConfig(**kw))


def test_late_configuration_is_identical_to_control():
    candidate, control=asdict(PortfolioSearchConfig()),asdict(PersistentSearchConfig())
    assert all(candidate[k]==v for k,v in control.items())


@pytest.mark.parametrize('kw',[{'portfolio_min_iterations':16},{'portfolio_max_mixture':float('nan')},
    {'portfolio_max_nodes':0},{'portfolio_iterations':20}])
def test_invalid_configuration(kw):
    with pytest.raises(ValueError): PortfolioSearchConfig(**kw)


def test_early_exact_native_commitments_preserve_fallback_and_previous_history(monkeypatch):
    state=position()
    search=policy(state)
    view=state.decision_view()
    valid=np.flatnonzero(~np.isin(HAND_ARRAY,view.board_cards).any(axis=1))
    rows={int(i):{1:.3,275:.7} for i in valid}
    monkeypatch.setattr(search,'_early_solve',lambda *a:rows)
    result=search.native_action_probabilities_from_view(view)
    assert result=={1:.3,275:.7}
    state.apply_native_action(275)
    state.apply_native_action(1)
    while state.is_chance_node():
        state.apply_native_action(next(c for c,_ in state.chance_outcomes()))
    search.beliefs.observe(state.decision_view())
    assert search.beliefs.likelihood(view,275)[HAND_INDEX[tuple(sorted(view.hole_cards))]]==.7
    assert search.diagnostics()['early_searched_decisions']==1


@pytest.mark.parametrize('error',[SearchBudgetExpired, RangeSearchLimit])
def test_rejected_early_search_records_exact_blueprint(error,monkeypatch):
    state=position()
    search=policy(state)
    def reject(*a): raise error()
    monkeypatch.setattr(search,'_early_solve',reject)
    view=state.decision_view()
    expected=native_probabilities(view,Uniform().action_probabilities_from_view(view))
    assert search.native_action_probabilities_from_view(view)==expected
    assert search.last_rows is None
    assert search.diagnostics()['early_fallback_decisions']==1
    i=HAND_INDEX[tuple(sorted(view.hole_cards))]
    for a,p in expected.items(): assert search.beliefs.likelihood(view,a)[i]==pytest.approx(p)


def test_deadline_after_finalization_recommits_blueprint(monkeypatch):
    state=position()
    search=policy(state)
    now=[100.]
    monkeypatch.setattr('hunl_escher.persistent_search.time.monotonic',lambda:now[0])
    def solve(*a):
        now[0]=131.
        return {i:{1:1.} for i in range(len(HANDS))}
    monkeypatch.setattr(search,'_early_solve',solve)
    view=state.decision_view()
    expected=native_probabilities(view,Uniform().action_probabilities_from_view(view))
    assert search.native_action_probabilities_from_view(view)==expected
    assert search.diagnostics()['early_fallback_decisions']==1
    assert search.diagnostics().get('early_searched_decisions',0)==0


def test_late_decision_uses_existing_engine_without_early_solver(monkeypatch):
    state=position(2)
    search=policy(state)
    seen=[]
    monkeypatch.setattr(search,'_early_solve',lambda *a:pytest.fail('early branch on turn'))
    monkeypatch.setattr(search,'_solve',lambda *a:seen.append(a) or None)
    search.native_action_probabilities(state)
    assert len(seen)==1
    assert search.diagnostics().get('early_search_attempts',0)==0


def test_current_round_root_freezes_own_early_probabilities():
    state=position()
    search=policy(state)
    view=state.decision_view()
    rows={i:{1:.4,275:.6} for i in range(len(HANDS))}
    search.beliefs.commit_native(view,rows,rows[HAND_INDEX[tuple(sorted(view.hole_cards))]])
    state.apply_native_action(275)
    opponent=state.decision_view()
    state.apply_native_action(opponent.min_raise_to)
    root,reach,fixed,required=search._early_root(state.decision_view())
    assert root._public_history==(0,0,0,0)
    assert set(fixed)=={public_context(view)}
    actions,matrix=fixed[public_context(view)]
    np.testing.assert_allclose(matrix[:,actions.index(275)],.6)
    assert public_context(opponent) not in fixed
    assert opponent.min_raise_to in required[public_context(opponent)]


def test_real_fullrange_early_solver_and_commit_smoke():
    state=position()
    search=policy(state,max_decision_seconds=15,portfolio_iterations=32,
                  portfolio_min_iterations=17,portfolio_average_delay=16,
                  portfolio_max_raises=1,threads=1)
    result=search.native_action_probabilities(state)
    assert sum(result.values())==pytest.approx(1.)
    assert search.diagnostics()['early_searched_decisions']==1
    assert search.diagnostics()['early_all_hand_sweeps']==32*len(HANDS)
    assert search.diagnostics()['early_model_game_certificate_count']==1
