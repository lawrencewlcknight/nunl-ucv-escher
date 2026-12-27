"""Independent numerical fixtures executed before scoring and in local tests."""
from __future__ import annotations

import numpy as np

from .game import load_hunl_game
from .modicum import HAND_INDEX, HANDS, BlueprintOracle
from .multi_range_search import MultiRangeSearch, library
from .multi_range_value import PairedPath, expected_loss
from .range_dcfr_search import DiscountedTurn
from .combined_range_search import CombinedRangeSearch


class _Prior:
    def action_probabilities_from_view(self, view):
        actions = np.flatnonzero(view.legal_mask)
        return {int(a): 1/len(actions) for a in actions}


def fixture(game, turn=False, holes=(48, 49, 0, 1)):
    s = game.new_initial_state()
    for card in holes:
        s.apply_native_action(card)
    board = iter((12, 17, 22, 27, 32))
    while len(s._cards) < (8 if turn else 9):
        s.apply_native_action(next(board) if s.is_chance_node() else 1)
    return s


def check_estimator(game):
    # Include an impossible AA/AK deal to catch missing blocker normalization.
    hands = (((48, 49), (4, 5)), ((48, 46), (0, 1)))
    ids = [[HAND_INDEX[tuple(sorted(h))] for h in seat] for seat in hands]
    reach = np.zeros((2, len(HANDS)))
    for i in range(2):
        reach[i, ids[i]] = [.27, .73] if i == 0 else [.6, .4]
    hands_mass = sum(reach[0, ids[0][i]]*reach[1, ids[1][j]]
                     for i in range(2) for j in range(2) if not (i == j == 0))

    def policy(step, opening, arm):
        rows = np.zeros((len(HANDS), 7))
        if step == 0:
            rows[ids[1], 6] = [.1, .8] if arm == 0 else [.95, .2]
        elif opening == 6:
            rows[ids[0], 0] = [.15, .75]
        rows[:, 1] = 1-rows.sum(1)
        return rows

    exact = np.zeros((2, 2))
    integrated = np.zeros((3, 2))
    mass = 0.
    for actions in ((1, 1), (6, 0), (6, 1)):
        s = fixture(game)
        path = PairedPath(s.decision_view().board_cards, reach, hero=1)
        prob = np.ones((2, 2, 2))
        for step, a in enumerate(actions):
            tables = [policy(step, actions[0], arm) for arm in range(2)]
            view = s.decision_view()
            _, value = path.action(view, tables, None, force=a)
            for arm in range(2):
                v = tables[arm][ids[view.actor], a]
                prob[arm] *= v if view.actor == 1 else v[:, None]
            s.apply_action(a)
        loss = expected_loss(path, view, a)
        row = path.settle(value)
        q = np.prod([event["q"] for event in path.log])
        mass += q
        integrated += q*np.array([row["returns_bb"], row["raw_is_bb"], loss])
        # Enumerate native settlements directly, with neither HandKernel nor IS.
        for i, left in enumerate(hands[0]):
            for j, right in enumerate(hands[1]):
                if set(left).intersection(right):
                    continue
                real = fixture(game, holes=left+right)
                for a in actions:
                    real.apply_action(a)
                value_bb = real.returns()[1]/100
                w = reach[0, ids[0][i]]*reach[1, ids[1][j]]/hands_mass
                exact += np.outer([value_bb, max(-value_bb, 0.)], prob[:, i, j]*w)
    np.testing.assert_allclose(mass, 1., atol=1e-12)
    error = float(np.max(abs(integrated-exact[[0, 0, 1]])))
    if not np.isfinite(error) or error > 1e-8 or abs(exact[0, 0]-exact[0, 1]) < .01:
        raise ArithmeticError("Public-path estimator failed direct river enumeration")

    # Exhaust all 44 legal river outcomes of a called turn shove.
    s = fixture(game, True)
    s.apply_action(6)
    real = []
    for card in sorted(set(range(52))-set(s._cards)):
        child = s.clone()
        child.apply_action(1)
        child.apply_action(card)
        real.append(child.returns()[0]/100)
    r = np.zeros_like(reach)
    r[0, ids[0][0]] = r[1, ids[1][1]] = 1.
    path = PairedPath(s.decision_view().board_cards, r, 0)
    call = np.zeros((len(HANDS), 7))
    call[:, 1] = 1.
    _, value = path.action(s.decision_view(), [call, call], None, force=1)
    np.testing.assert_allclose(value, np.mean(real), atol=1e-9)
    np.testing.assert_allclose(expected_loss(path, s.decision_view(), 1),
                               np.mean(np.maximum(-np.array(real), 0.)), atol=1e-9)
    p, b = path.chance_moments(20000)
    np.testing.assert_allclose(p.sum(1), 1., atol=1e-12)
    np.testing.assert_allclose(b.sum(1), np.mean(real), atol=1e-9)
    return dict(max_error_bb=error, rivers=len(real), river_exact_bb=exact[0].tolist())


def check_solver(game):
    reach = np.linspace(.1, 1., 2*len(HANDS)).reshape(2, -1)
    errors = []
    for turn in (True, False):
        state = fixture(game, turn)
        kwargs = dict(threads=2, max_raises=1, average_delay=0, batch_size=48 if turn else 1)
        source = reach[1-state.current_player()]
        a = MultiRangeSearch(game, state, reach, BlueprintOracle(_Prior(), 50000),
                             alternatives=np.tile(source, (3, 1)), **kwargs)
        try:
            b = (DiscountedTurn if turn else CombinedRangeSearch)(
                game, state, reach, BlueprintOracle(_Prior(), 50000), **kwargs)
            try:
                a.advance(4)
                b.advance(4)
                if a.iterations != 4 or b.iterations != 4:
                    raise AssertionError("Incomplete equivalence check")
                errors.append(float(abs(a.root_policy()-b.root_policy()).max()))
                for key, node in a.nodes.items():
                    np.testing.assert_allclose(node.regrets, b.nodes[key].regrets, atol=1e-8, rtol=1e-9)
                before = a.dispatch.state.copy()
                root = a.root_policy().copy()
                a._abort_after_card = 48
                a.advance(1)
                np.testing.assert_array_equal(a.dispatch.state, before)
                np.testing.assert_array_equal(a.root_policy(), root)
                if a.iterations != 4:
                    raise AssertionError("Cancelled update published")
            finally:
                b.close()
        finally:
            a.close()
    if not np.isfinite(errors).all() or max(errors) > 1e-8:
        raise ArithmeticError("Equal scenarios must reproduce the original policies")
    return dict(max_policy_error=max(errors), atomic_cancel=True)


def check_model(game, blueprint, model):
    """Force a turn shove on a fixed board. No playing-strength observation."""
    from .multi_range_study import CONFIG, MultiRangePolicy, alternate_reaches, prefix
    from .range_v2_model import RangeV2Policy
    s = fixture(game, True)
    s.apply_action(6)
    view = s.decision_view()
    central, errors = [], []
    for cls in (MultiRangePolicy, RangeV2Policy):
        agent = cls(game, blueprint, CONFIG, model)
        try:
            # All earlier decisions by the acting seat are P368 commitments.
            prefix(game, view.public_history, tuple(view.board_cards), [agent], "v2", view.actor, agent.oracle)
            public, reach = agent.beliefs.at(view)
            central.append(reach.copy())
            if cls is MultiRangePolicy:
                alt = alternate_reaches(agent.beliefs, view.actor, view.board_cards)
                if alt.shape != (3, len(HANDS)) or np.any(alt < 0):
                    raise ArithmeticError("Invalid alternate posterior")
                np.testing.assert_allclose(alt.sum(1), 1., atol=1e-10)
            solver = agent._make_range_search(2, game, public, reach, agent.oracle,
                        threads=CONFIG.solver_threads, batch_size=48, average_delay=0)
            try:
                solver.advance(4)
                if solver.iterations != 4:
                    raise ArithmeticError("Missing real-model sweep")
                policy = solver.root_policy()
                valid = ~np.isin(np.asarray(HANDS), view.board_cards).any(1)
                np.testing.assert_allclose(policy[valid].sum(1), 1., atol=1e-8)
                errors.append(float(np.abs(policy[valid].sum(1)-1.).max()))
            finally:
                solver.close()
        finally:
            agent.close()
    np.testing.assert_allclose(*central, atol=1e-12, rtol=0.)
    return dict(max_probability_error=max(errors), identical_central_reach=True)


def preflight():
    game = load_hunl_game()
    return dict(native_key=library()[1], estimator=check_estimator(game),
                solver=check_solver(game), status="VERIFIED")
