"""One shared v2 turn trajectory and two paired river evaluations per live turn."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import numpy as np

from .continual_search import RiverPolicy, TurnPolicy
from .game import STACK_CHIPS
from .modicum import HAND_ARRAY, rebuild_public
from .multi_range_study import (CONFIG, RIVALS, REACH_CHUNK, decision, dummy, early_deal,
                                guard, prefix, scripted, stratum)
from .multi_range_value import PairedPath, expected_loss, sampled_settlement
from .parallel_search import ParallelBlueprintOracle
from .range_dcfr_model import LARGE_POT
from .range_dcfr_search import RangeDCFRPolicy, blueprint_matrix
from .range_v2_model import RangeV2Policy

SEED = 36852901
ROLES = ("continual", "control", "shared", "opponent")


def survey(game, blueprint, index, deadline, count=REACH_CHUNK):
    rival, hero = stratum(index)
    rng = np.random.default_rng([SEED, 0, index])
    reached = 0
    for _ in range(count):
        guard(deadline)
        reached += int(early_deal(game, blueprint, rival, hero, rng) is not None)
    return dict(index=index, rival=rival, hero=hero, trials=count, reached=reached)


def river_cards(path, stake, rng):
    """Two marginally correct draws, half a CDF apart, on identical true reaches."""
    if not np.array_equal(path.reach[0], path.reach[1]) or not np.allclose(path.w, 1):
        raise ValueError("River fork requires a shared turn")
    p, _ = path.chance_moments(stake)
    if p.min() < -1e-12 or abs(p[0].sum()-1.) > 1e-9 or p.max() > 1/44+1e-10:
        raise ArithmeticError("Invalid blocker-conditioned river probabilities")
    cdf = np.maximum(p[0], 0.).cumsum()
    u = rng.random()
    cards = [int(np.searchsorted(cdf, q*cdf[-1], side="right")) for q in (u, (u+.5) % 1)]
    if len(set(cards)) != 2 or max(cards) >= 52 or any(p[0, c] <= 0 for c in cards):
        raise ArithmeticError("Invalid paired river draws")
    return cards


def rival_agent(game, blueprint, model, rival, config):
    if rival == "v1":
        return RangeDCFRPolicy(game, blueprint, config, model.v1)
    if rival == "v2":
        return RangeV2Policy(game, blueprint, config, model)
    if rival not in RIVALS[2:]:
        raise ValueError("Unknown opponent")
    return None


def opponent_rows(agent, view, rival, oracle, deadline, records):
    if agent is None:
        return scripted(rival, view, blueprint_matrix(view, oracle), HAND_ARRAY)
    return decision(agent, view, "opponent", deadline, records)


def fork_commitments(source, target):
    """Copy only frozen own rows. Recompute estimates from the public history.

    Neither future strategic tables nor the other player's true probabilities
    are observations. Each branch has independent belief and search caches.
    """
    target.beliefs.own_contexts.update(source.beliefs.own_contexts)
    target.beliefs.committed_policies.update(source.beliefs.committed_policies)


def settle(path, view, action, value, seed):
    return dict(expected_loss_bb=expected_loss(path, view, action).tolist(),
                sampled_delta_bb=sampled_settlement(path, view, action, np.random.default_rng(seed)),
                **path.settle(value))


def river_leg(game, blueprint, model, index, leg, deadline, turn, opponent, state, common, card):
    rival, hero = stratum(index)
    path = deepcopy(common)
    path.river(state._spent()[0], None, force=card)
    s = rebuild_public(game, state._public_history+(0.,), path.board, dummy(path.board))
    agents = [RiverPolicy(game, blueprint, turn.config, model, plan=turn.plan, protected=flag)
              for flag in (True, False)]
    other = None
    records = []
    rng = np.random.default_rng([SEED, 4, index, leg])
    independent = False
    try:
        for agent in agents:
            fork_commitments(turn, agent)
        if opponent is not None:
            other = rival_agent(game, blueprint, model, rival, opponent.config)
            fork_commitments(opponent, other)
        oracle = ParallelBlueprintOracle(blueprint, turn.config.policy_cache_size, {})
        for step in range(game.max_game_length()+1):
            guard(deadline)
            v = s.decision_view()
            if v.actor != hero:
                table = opponent_rows(other, v, rival, oracle, deadline, records)
                strategies = [table, table]
            else:
                # A missing public prefix cannot re-enter the saved subtree.
                # Until divergence, unmatched arms are the very same v2 call.
                if turn.plan is not None and turn.plan.matches(v):
                    independent = True
                if not independent:
                    table = decision(agents[1], v, "shared", deadline, records)
                    records[-1].update(matched=False, protected=False)
                    strategies = [table, table]
                else:
                    strategies = [None, None]
                    order = (0, 1) if (index//8+leg+step) % 2 == 0 else (1, 0)
                    for i in order:
                        if path.w[i] > 0:
                            strategies[i] = decision(agents[i], v, ROLES[i], deadline, records)
                            records[-1].update(agents[i].audit)
            a, value = path.action(v, strategies, rng)
            s.apply_action(a)
            if s.is_terminal():
                result = settle(path, v, a, value, [SEED, 5, index, leg])
                if not independent and abs(result["delta_bb"]) > 1e-8:
                    raise ArithmeticError("Identical strategies produced a nonzero paired gain")
                return dict(card=card, decisions=records, **result)
        raise RuntimeError("Overlong river betting sequence")
    finally:
        for agent in agents:
            agent.close()
        if other is not None:
            other.close()


def aggregate(samples):
    """One independent outcome per initial turn. Never count branches as hands."""
    keys = ("returns_bb", "expected_loss_bb", "raw_is_bb", "delta_bb",
            "unadjusted_delta_bb", "sampled_delta_bb")
    return {k: np.mean([row[k] for row in samples], axis=0).tolist() for k in keys}


def position(game, blueprint, model, index, deadline, config=CONFIG):
    rival, hero = stratum(index)
    deal_rng = np.random.default_rng([SEED, 1, index])
    attempts = 0
    while True:
        guard(deadline)
        attempts += 1
        root = early_deal(game, blueprint, rival, hero, deal_rng)
        if root is not None:
            break
    history, board = root
    turn = TurnPolicy(game, blueprint, replace(config, seed=SEED+2*index), model)
    opponent = rival_agent(game, blueprint, model, rival, replace(config, seed=SEED+2*index+1))
    records = []
    try:
        oracle = ParallelBlueprintOracle(blueprint, config.policy_cache_size, {})
        players = [turn]+([opponent] if opponent is not None else [])
        state, reach = prefix(game, history, board, players, rival, hero, oracle, hero_count=1)
        common = PairedPath(board, reach, hero)
        pot = int(state.decision_view().pot)
        row = dict(index=index, hero=hero, rival=rival, history=list(history), board=list(board),
                   attempts=attempts, pot=pot, large=pot >= LARGE_POT, decisions=records,
                   river_pot=None, large_river=False)
        rng = np.random.default_rng([SEED, 2, index])
        for _ in range(game.max_game_length()+1):
            guard(deadline)
            v = state.decision_view()
            if v.actor == hero:
                table = decision(turn, v, "shared", deadline, records)
            else:
                table = opponent_rows(opponent, v, rival, oracle, deadline, records)
            a, value = common.action(v, [table, table], rng)
            state.apply_action(a)
            if state.is_terminal() or (state.is_chance_node() and min(state._spent()) == STACK_CHIPS):
                result = settle(common, v, a, value, [SEED, 6, index])
                if abs(result["delta_bb"]) > 1e-8:
                    raise ArithmeticError("A shared turn cannot produce an advantage")
                return dict(row, rivers=[], inherited_sweeps=0, **result)
            if state.is_chance_node():
                row["river_pot"] = int(sum(state._spent()))
                row["large_river"] = row["river_pot"] >= LARGE_POT
                cards = river_cards(common, state._spent()[0], np.random.default_rng([SEED, 3, index]))
                samples = [river_leg(game, blueprint, model, index, j, deadline, turn,
                                     opponent, state, common, card) for j, card in enumerate(cards)]
                return dict(row, rivers=samples, inherited_sweeps=turn.plan.sweeps if turn.plan else 0,
                            **aggregate(samples))
        raise RuntimeError("Overlong shared turn")
    finally:
        turn.close()
        if opponent is not None:
            opponent.close()
