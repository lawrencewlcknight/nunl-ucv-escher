"""Fail closed on incorrect values, warm starts, native updates or branch selection."""
from __future__ import annotations

from types import MappingProxyType
import numpy as np

from .combined_range_search import CombinedRangeSearch
from .continual_search import ProtectedRiver, TurnPlan, TurnPolicy, library
from .game import load_hunl_game
from .modicum import HAND_INDEX, HANDS, BlueprintOracle, public_context
from .multi_range_checks import _Prior, fixture, check_estimator
from .multi_range_study import CONFIG, prefix


def reference_plan(view, rows):
    return TurnPlan(view.actor, 64, MappingProxyType({public_context(view): ((0, 1), rows)}))


def check_gadget(game):
    """Direct fold/call settlements for a forced shove, including a blocked holding."""
    s = fixture(game)
    s.apply_action(6)
    v = s.decision_view()
    rows = np.tile([.25, .75], (len(HANDS), 1))
    reach = np.zeros((2, len(HANDS)))
    hero, rival = HAND_INDEX[(48, 49)], HAND_INDEX[(0, 1)]
    reach[0, hero] = reach[1, rival] = 1.
    plan = reference_plan(v, rows)
    solver = ProtectedRiver(game, s, reach, BlueprintOracle(_Prior(), 50000), plan=plan,
                            threads=2, average_delay=0)
    try:
        ev = sum(p*s.child(a).returns()[1]/100 for a, p in enumerate(rows[hero]))
        np.testing.assert_allclose(solver.outside[rival], ev, atol=1e-10, rtol=0)
        np.testing.assert_allclose(solver.outside[HAND_INDEX[(0, 48)]], 0., atol=1e-10)
        np.testing.assert_allclose(solver.root.regrets[hero], rows[hero])
        solver.advance(12)
        if solver.iterations != 12 or solver.dispatch.state[0, rival] <= 0:
            raise ArithmeticError("Opt-out did not protect a losing holding")
        before = solver.dispatch.state.copy(), solver.root_policy().copy()
        for stop in (0, 1, -1):
            solver._abort_after_seat = stop
            solver._abort_after_card = 48
            solver.advance(1)
            np.testing.assert_array_equal(solver.dispatch.state, before[0])
            np.testing.assert_array_equal(solver.root_policy(), before[1])
            if solver.iterations != 12:
                raise ArithmeticError("Interrupted CFR+ round published")
        solver._abort_after_card = solver._abort_after_seat = -1
        solver.advance(1)
        if solver.iterations != 13:
            raise ArithmeticError("Interrupted solver cannot resume")
        return dict(direct_bb=float(ev), computed_bb=float(solver.outside[rival]), atomic_cancel=True)
    finally:
        solver.close()


def check_identity(game):
    """With protection and initial regrets disabled the two engines must agree."""
    s = fixture(game)
    reach = np.linspace(.1, 1., 2*len(HANDS)).reshape(2, -1)
    kwargs = dict(max_raises=1, average_delay=0, threads=2)
    b = CombinedRangeSearch(game, s, reach, BlueprintOracle(_Prior(), 50000), **kwargs)
    try:
        tables = {k: (n.actions, n.default) for k, n in b.nodes.items()}
        plan = TurnPlan(s.current_player(), 64, MappingProxyType(tables))
        a = ProtectedRiver(game, s, reach, BlueprintOracle(_Prior(), 50000), plan=plan,
                           protection=0., warm_bb=0., **kwargs)
        try:
            a.advance(16)
            b.advance(16)
            if a.inherited is None or a.iterations != 16 or b.iterations != 16:
                raise ArithmeticError("Missing identity updates")
            for k, node in a.nodes.items():
                np.testing.assert_allclose(node.regrets, b.nodes[k].regrets, atol=1e-9, rtol=1e-10)
                np.testing.assert_allclose(node.strategy_sum, b.nodes[k].strategy_sum, atol=1e-9, rtol=1e-10)
            return float(np.max(abs(a.root_policy()-b.root_policy())))
        finally:
            a.close()
    finally:
        b.close()


def preflight():
    game = load_hunl_game()
    return dict(native_key=library()[1], estimator=check_estimator(game), gadget=check_gadget(game),
                disabled_policy_error=check_identity(game), status="VERIFIED")


def check_model(game, blueprint, model):
    """Short numerical fixture using staged weights. No scored deal or pilot."""
    s = fixture(game, True)
    v = s.decision_view()
    agent = TurnPolicy(game, blueprint, CONFIG, model)
    try:
        prefix(game, v.public_history, tuple(v.board_cards), [agent], "v2", v.actor, agent.oracle)
        state, reach = agent.beliefs.at(v)
        settings = dict(max_raises=1, average_delay=0, threads=CONFIG.solver_threads)
        solver = agent._make_range_search(2, game, state, reach, agent.oracle, batch_size=48, **settings)
        try:
            solver.advance(3)
            plan = TurnPlan.capture(solver)
        finally:
            solver.close()
        del solver
        # Check through, then use only the matching river. Commit the entire
        # first seat's policy for the purpose of the fixture's range replay.
        from .multi_range_study import commit
        rows = np.zeros((len(HANDS), 7))
        rows[:, 1] = 1.
        commit(agent, v, rows)
        for action in (1, 1, 32):
            s.apply_action(action)
        if not plan.matches(s.decision_view()) or {k[1][-1] for k in plan.tables} != set(range(52))-set(v.board_cards):
            raise ArithmeticError("Missing turn branch")
        public, reach = agent.beliefs.at(s.decision_view())
        river = ProtectedRiver(game, public, reach, agent.oracle, plan=plan, **settings)
        try:
            river.advance(8)
            if river.inherited is None or river.iterations != 8 or not np.isfinite(river.outside).all():
                raise ArithmeticError("Staged model handoff failed")
            valid = river.kernels[river.board].valid
            np.testing.assert_allclose(river.root_policy()[valid].sum(1), 1., atol=1e-8)
            return dict(boards=48, inherited_nodes=len(plan.tables), river_rounds=river.iterations)
        finally:
            river.close()
    finally:
        agent.close()
