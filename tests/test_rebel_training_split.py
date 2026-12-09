"""Public-root separation must survive descendant expansion and self-play."""
from dataclasses import replace

import numpy as np

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import HANDS
from hunl_escher.rebel_belief import PBS, BeliefTarget
from hunl_escher.rebel_training import exclude_heldout_targets, bounded_replay, stratum


def test_filter_catches_heldout_preflop_descendants_and_flop_families():
    game=load_hunl_game()
    state=game.new_initial_state()
    for card in (0,1,2,3):
        state.apply_native_action(card)
    root=PBS.from_state(state,np.ones((2,len(HANDS))))
    state.apply_native_action(1)
    descendant=PBS.from_state(state,root.reach)
    state.apply_native_action(1)
    for card in (10,20,30):
        state.apply_native_action(card)
    flop=PBS.from_state(state,root.reach)
    state.apply_native_action(1)
    state.apply_native_action(1)
    state.apply_native_action(40)
    turn=PBS.from_state(state,root.reach)
    different=replace(flop,board_cards=(11,21,31))
    records=[BeliefTarget(p) for p in (root,descendant,flop,turn,different)]
    accepted=exclude_heldout_targets(records,[(30,10,20)],[descendant.public_history])
    assert accepted==[records[0],records[-1]]
    # Neither sampled ranges nor later street/action variations permit leakage.
    assert exclude_heldout_targets(accepted,[(10,20,30)],[descendant.public_history])==accepted


def test_replay_protects_value_targets_from_descendant_policy_volume():
    from types import SimpleNamespace
    targets=[]
    for value,count in ((True,10),(False,100)):
        for board in ((),(10,20,30),(10,20,30,40),(10,20,30,40,50)):
            for _ in range(count):
                targets.append(SimpleNamespace(values=0 if value else None,
                    pbs=SimpleNamespace(phase='decision',board=board)))
    selected=bounded_replay(targets,40,np.random.default_rng(1))
    assert len(selected)==len({id(x) for x in selected})==40
    values=[t for t in selected if t.values is not None]
    assert len(values)==20
    assert {stratum(t.pbs) for t in values}=={'decision_0','decision_3','decision_4','decision_5'}
    assert [id(t) for t in selected]==[id(t) for t in bounded_replay(targets,40,np.random.default_rng(1))]
