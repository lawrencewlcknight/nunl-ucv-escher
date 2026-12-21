"""Independent per-arm soft deadlines and child/parent safety watchdogs."""
from contextlib import nullcontext
from copy import deepcopy

import pytest

from hunl_escher import expanded_tree_evaluate as evaluator
from hunl_escher import throughput_search_evaluate as shared
from test_throughput_search_evaluate import ToyGame
from test_combined_search_evaluate import make_collector, Clock as ParentClock, row as parent_row


class Clock:
    def __init__(self): self.now = 0.
    def __call__(self): return self.now


def run_pair(candidate_seconds=295., control_seconds=55., deadline=10000.):
    clock, calls, guards, active = Clock(), [], [], []
    class Policy:
        def __init__(self,arm): self.arm=arm
        def reset_hand(self): pass
        def close(self): pass
        def diagnostics(self): return {}
        def action_probabilities_from_view(self, view, *, decision_deadline):
            calls.append((self.arm,clock(),decision_deadline))
            clock.now += candidate_seconds if self.arm=='expanded_tree' else control_seconds
            return {0:1.}
    def guard(seconds):
        guards.append(seconds)
        return nullcontext()
    def progress(row):
        if row.get('active_decision'):
            active.append(deepcopy(row['active_decision']))
    game=ToyGame()
    row=evaluator.duplicate_group(game,None,{arm:{} for arm in evaluator.ARMS},
        seed=evaluator.DEFAULT_SEED,phase='main',group_id=0,
        deadline=deadline,clock=clock,factory=lambda arm,*a:Policy(arm),guard=guard,progress=progress)
    return row,calls,guards,active,game


def test_candidate_gets_300_seconds_and_330_guard_control_retains_60_and_75():
    row,calls,guards,active,game=run_pair()
    assert row['complete'],row.get('error')
    assert guards==[330.,75.,75.,330.]
    for arm,started,deadline in calls:
        assert deadline-started==evaluator.DECISION_SECONDS_BY_ARM[arm]
    for value in active:
        arm=value['arm']
        assert value['decision_allowance_seconds']==evaluator.DECISION_SECONDS_BY_ARM[arm]
        assert value['hard_guard_seconds']==evaluator.HARD_DECISION_SECONDS_BY_ARM[arm]
        assert value['hard_deadline_monotonic']-value['started_monotonic']==value['hard_guard_seconds']
    assert row['decision_seconds']['expanded_tree']==[295.,295.]
    assert row['decision_seconds']['combined']==[55.,55.]


@pytest.mark.parametrize('candidate,control,expected_actions',[(330.,1.,0),(100.,75.,1)])
def test_measured_guard_blocks_overdue_action_independently(candidate,control,expected_actions):
    row,calls,guards,active,game=run_pair(candidate,control)
    assert not row['complete'] and 'DecisionHardLimit' in row['error']
    assert len(game.states[0].actions)==expected_actions


def test_fixed_study_deadline_clips_long_candidate_and_excludes_unfinished_pair():
    row,calls,guards,active,game=run_pair(20.,1.,deadline=20.)
    assert calls[0]==('expanded_tree',0.,20.)
    assert not row['complete'] and not row['legs_bb']
    assert 'error' not in row
    assert not game.states[0].actions


@pytest.mark.parametrize('arm,hard,should_fail',[('expanded_tree',330.,False),('combined',75.,True)])
def test_parent_watchdog_obeys_the_published_arm_limit(monkeypatch,arm,hard,should_fail):
    clock=ParentClock()
    def on_task(runner,task):
        value=parent_row(0,complete=False)
        value['active_decision']=dict(arm=arm,started_monotonic=0.,
            hard_deadline_monotonic=hard,hard_guard_seconds=hard)
        runner.progress.put((0,'progress',value))
    runner=make_collector(monkeypatch,clock,on_task)
    result=runner.collect_until(100.,started=0.)
    if should_fail:
        assert '75-second hard guard' in result['error']
        assert not result['time_budget_reached']
    else:
        assert result['error'] is None and result['time_budget_reached']
    assert not result['rows'] and len(result['partial'])==1 and runner.closed


@pytest.mark.parametrize('soft,hard',[
    ({'x':300.},{'x':330.}),
    ({'expanded_tree':300.,'combined':60.},{'expanded_tree':300.,'combined':75.}),
    ({'expanded_tree':float('nan'),'combined':60.},{'expanded_tree':330.,'combined':75.}),
])
def test_incomplete_or_invalid_budget_maps_fail_before_starting_a_hand(soft,hard):
    with pytest.raises(ValueError):
        shared.duplicate_group(ToyGame(),None,{},seed=1,phase='main',group_id=0,
            arms=evaluator.ARMS,decision_seconds_by_arm=soft,hard_decision_seconds_by_arm=hard)
