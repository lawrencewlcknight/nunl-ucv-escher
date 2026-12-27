"""White-box evaluation of two full, repeatedly re-solving agents on shared public paths."""
from __future__ import annotations

from dataclasses import replace
import time

import numpy as np

from .game import STACK_CHIPS
from .modicum import HAND_INDEX, HANDS, HAND_ARRAY, native_from_code, rebuild_public
from .multi_range_search import MultiRangePolicy, alternate_reaches
from .multi_range_value import PairedPath, expected_loss, normalize, sampled_settlement
from .parallel_search import ParallelBlueprintOracle
from .range_dcfr_evaluate import CONFIG
from .range_dcfr_model import LARGE_POT
from .range_dcfr_search import RangeDCFRPolicy, blueprint_matrix
from .range_v2_model import RangeV2Policy
from .throughput_search_evaluate import decision_guard

SEED = 36832901
RIVALS = ("v1", "v2", "aggressive", "conservative")
ROLES = ("robust", "control", "opponent")
REACH_CHUNK = 512


def stratum(index):
    return RIVALS[index % 4], (index//4) % 2


def guard(deadline, required=0.):
    if time.monotonic()+required >= deadline:
        raise TimeoutError("Insufficient study time remaining")


def scripted(name, view, prior, hands):
    """Held-out opponents. Distinct from the v2 teachers and candidate scenarios."""
    if name not in RIVALS[2:]:
        raise ValueError("Unknown held-out style")
    rank = np.asarray(hands)//4
    pair = rank[:, 0] == rank[:, 1]
    hit = np.isin(rank, np.asarray(view.board_cards, int)//4).any(1)
    strong = pair | hit | (rank.min(1) >= 8)
    rows = prior.copy()
    # Aggression varies with missed flops, sizing and position. The cautious
    # opponent gives up weak hands more often and restricts large re-raises.
    if name == "aggressive":
        rows[:, 0] *= .65
        rows[:, 2:] *= np.where(strong, 1.3, 2.1)[:, None]
        rows[:, 4:6] *= 1.45 if view.actor == 0 else 1.2
    else:
        rows[:, 0] *= np.where(strong, 1.05, 2.2)
        rows[:, 2:] *= np.where(strong, 1.1, .48)[:, None]
        rows[:, 5:] *= .65
    return normalize(rows)


def early_deal(game, blueprint, rival, hero, rng):
    """Rejection sampler or independent frequency survey. Drop all sampled holes."""
    state = game.new_initial_state()
    deck = iter(rng.permutation(52)[:9])
    while not state.is_terminal():
        if state.is_chance_node():
            state.apply_action(int(next(deck)))
            continue
        view = state.decision_view()
        if view.street >= 2:
            if view.street != 2:
                raise ValueError("Skipped turn decision")
            return tuple(view.public_history), tuple(view.board_cards)
        p = blueprint.action_probabilities_from_view(view)
        prior = normalize(np.array([[p.get(a, 0.) for a in range(7)]], float))
        if view.actor != hero and rival in RIVALS[2:]:
            prior = scripted(rival, view, prior, [view.hole_cards])
        state.apply_action(int(rng.choice(7, p=prior[0])))
    return None


def survey(game, blueprint, index, deadline, count=REACH_CHUNK):
    rival, hero = stratum(index)
    rng = np.random.default_rng([SEED, 0, index])
    reached = 0
    for _ in range(count):
        guard(deadline)
        reached += int(early_deal(game, blueprint, rival, hero, rng) is not None)
    return dict(index=index, rival=rival, hero=hero, trials=count, reached=reached)


def dummy(board):
    cards = tuple(c for c in range(52) if c not in board)[:4]
    return cards[:2], cards[2:]


def commit(agent, view, table):
    rows = {i: {a: float(row[a]) for a in range(7) if row[a] > 0}
            for i, row in enumerate(table)}
    agent.beliefs.commit_rows(view, rows, rows[HAND_INDEX[tuple(sorted(view.hole_cards))]])


def prefix(game, history, board, agents, rival, hero, oracle, *, hero_count=2):
    """Reconstruct true early reach separately from the agents' internal beliefs."""
    state = game.new_initial_state()
    a, b = dummy(board)
    cards = iter(a+b+board)
    reach = np.ones((2, len(HANDS)))
    for c in history:
        if c == 0:
            state.apply_native_action(next(cards))
            continue
        view = state.decision_view()
        table = blueprint_matrix(view, oracle)
        if view.actor != hero and rival in RIVALS[2:]:
            table = scripted(rival, view, table, HAND_ARRAY)
        for agent in (agents[:hero_count] if view.actor == hero else agents[hero_count:]):
            commit(agent, view, table)
        action = native_from_code(c)
        reach[view.actor] *= table[:, view.native_actions.index(action)]
        state.apply_native_action(action)
    if state.decision_view().street != 2 or tuple(state._cards[4:]) != board:
        raise ValueError("Not a live turn")
    return state, reach


def decision(agent, view, role, deadline, records):
    """Use an arbitrary public representative only for the existing scalar API.

    No sampled private deal survives prefix generation. A change of dummy at
    river must not reset accumulated beliefs. Commitments cover every hand.
    """
    if agent.hero is not None:
        if view.actor != agent.hero or view.public_history[:len(agent.last_history)] != agent.last_history:
            raise ValueError("Unexpected change of public line or seat")
        agent.hand = tuple(sorted(view.hole_cards))
    guard(deadline, 75.)
    before = agent.diagnostics()
    start = time.monotonic()
    with decision_guard(75.):
        played = agent.action_probabilities_from_view(view,
                    decision_deadline=start+agent.config.max_decision_seconds)
    elapsed = time.monotonic()-start
    if elapsed >= 75.:
        raise TimeoutError("Measured decision exceeded watchdog")
    after = agent.diagnostics()
    applied = after.get("searched_decisions", 0) > before.get("searched_decisions", 0)
    stats = agent.last_solve_diagnostics
    info = dict(role=role, street=view.street, seconds=elapsed, applied=applied,
                iterations=int(stats.get("iterations", 0)), selector=stats.get("selector_mean"),
                central_river_nashconv_bb=(after.get("river_search_nash_conv_bb_sum", 0.)
                   -before.get("river_search_nash_conv_bb_sum", 0.)) if
                   after.get("river_certificate_count", 0) > before.get("river_certificate_count", 0) else None)
    records.append(info)
    if agent.last_rows is None:
        rows = blueprint_matrix(view, agent.oracle)
    else:
        rows = np.zeros((len(HANDS), 7))
        for h, probs in agent.last_rows.items():
            rows[h] = [probs.get(a, 0.) for a in range(7)]
    representative = HAND_INDEX[tuple(sorted(view.hole_cards))]
    if not np.allclose(rows[representative], [played.get(a, 0.) for a in range(7)], atol=2e-6):
        raise ValueError("Scalar decision and all-hand strategy differ")
    return rows


def disagreement(game, blueprint, model, config, hero, history, board, agents):
    """Independent pre-action diagnostic. No warming either timed agent's cache."""
    probe = MultiRangePolicy(game, blueprint, config, model)
    try:
        probe.beliefs.own_contexts.update(agents[0].beliefs.own_contexts)
        probe.beliefs.committed_policies.update(agents[0].beliefs.committed_policies)
        v = rebuild_public(game, history, board, dummy(board)).decision_view()
        _, reach = probe.beliefs.at(v)
        alt = alternate_reaches(probe.beliefs, hero, board)
        return float(.5*np.abs(normalize(alt)-normalize(reach[1-hero])).sum(1).max())
    finally:
        probe.close()


def position(game, blueprint, model, index, deadline, config=CONFIG):
    rival, hero = stratum(index)
    rng = np.random.default_rng([SEED, 1, index])
    attempts = 0
    while True:
        guard(deadline)
        attempts += 1
        root = early_deal(game, blueprint, rival, hero, rng)
        if root is not None:
            break
    history, board = root
    settings = replace(config, seed=SEED+2*index)
    agents = [MultiRangePolicy(game, blueprint, settings, model),
              RangeV2Policy(game, blueprint, settings, model)]
    other = replace(config, seed=SEED+2*index+1)
    if rival == "v1":
        agents.append(RangeDCFRPolicy(game, blueprint, other, model.v1))
    elif rival == "v2":
        agents.append(RangeV2Policy(game, blueprint, other, model))
    records = []
    try:
        oracle = ParallelBlueprintOracle(blueprint, config.policy_cache_size, {})
        state, reach = prefix(game, history, board, agents, rival, hero, oracle)
        tv = disagreement(game, blueprint, model, settings, hero, history, board, agents)
        path = PairedPath(board, reach, hero)
        pot = int(state.decision_view().pot)
        action_rng = np.random.default_rng([SEED, 2, index])
        for step in range(game.max_game_length()+1):
            guard(deadline)
            view = state.decision_view()
            if view.actor == hero:
                strategies = [None, None]
                # Counterbalance call order within each opponent/seat stratum.
                for i in ((0, 1) if (index//8+step) % 2 == 0 else (1, 0)):
                    if path.w[i] > 0:
                        strategies[i] = decision(agents[i], view, ROLES[i], deadline, records)
            else:
                if len(agents) == 3:
                    table = decision(agents[2], view, ROLES[2], deadline, records)
                else:
                    table = scripted(rival, view, blueprint_matrix(view, oracle), HAND_ARRAY)
                strategies = [table, table]
            a, value = path.action(view, strategies, action_rng)
            state.apply_action(a)
            if state.is_terminal() or (state.is_chance_node() and min(state._spent()) == STACK_CHIPS):
                loss = expected_loss(path, view, a)
                sampled = sampled_settlement(path, view, a, np.random.default_rng([SEED, 3, index]))
                return dict(index=index, rival=rival, hero=hero, attempts=attempts,
                            board=list(board), history=list(history), pot=pot, large=pot >= LARGE_POT,
                            disagreement=tv, high_disagreement=tv >= .10, decisions=records,
                            expected_loss_bb=loss.tolist(), sampled_delta_bb=sampled, **path.settle(value))
            if state.is_chance_node():
                card = path.river(state._spent()[0], action_rng)
                # A legal public river may coincide with a previously chosen dummy.
                # Preserve the true ranges and reconstruct the engine from public data.
                state = rebuild_public(game, state._public_history+(0.,), board+(card,), dummy(board+(card,)))
        raise RuntimeError("Overlong public path")
    finally:
        for agent in agents:
            agent.close()
