"""Blocked, paired postflop simulations and regularised preflop payoffs in bb."""
from __future__ import annotations

import numpy as np

from .offline_continuation import predict
from .offline_preflop import N, SEED, STACK_BB, check, draw_holes
from .strategic_features import rank_cards


def sample_cards(cells, rng, repeats):
    """Exact conditional joint deals. Balance boards via disjoint deck slices."""
    if not 1 <= repeats <= 9:
        raise ValueError("Expected at most nine disjoint boards per deck")
    holes = draw_holes(cells, rng)
    # Shuffle the 48 residual cards independently per private deal.
    valid = np.ones((len(cells), 52), bool)
    valid[np.arange(len(cells))[:, None], holes] = False
    deck = np.nonzero(valid)[1].reshape(-1, 48)
    boards = rng.permuted(deck, axis=1)[:, :5*repeats].reshape(-1, 5)
    holes = np.repeat(holes, repeats, axis=0)
    ranks = [rank_cards(np.column_stack((h, boards)))[0] for h in (holes[:, :2], holes[:, 2:])]
    return holes, boards, np.sign(ranks[0]-ranks[1])


def showdown_batch(cells, seed, samples, deadline):
    """Average sign of net showdown winnings. Symmetry handles seat reversal."""
    rng = np.random.default_rng([SEED, 50, seed])
    result = np.zeros(len(cells))
    for offset in range(0, samples, 64):
        check(deadline)
        n = min(64, samples-offset)
        values = sample_cards(np.repeat(cells, n), rng, 1)[2]
        result += values.reshape(len(cells), n).sum(1)
    return result/samples


def simulate(game, blueprint, model, paths, desc, holes, boards, rng, deadline):
    """Play every boundary with the same private cards, board and per-seat uniforms.

    Only the acting player's DecisionView and public range descriptors enter
    inference. Chance cards are exposed to a policy as the engine deals them.
    """
    results = np.full((len(holes), len(paths)), np.nan)
    uniforms = {}
    active = []
    for i, cards in enumerate(holes):
        start = game.new_initial_state()
        for c in cards:
            start.apply_native_action(int(c))
        for b, path in enumerate(paths):
            state = start.clone()
            for a in path:
                state.apply_native_action(a)
            if not state.is_chance_node() or max(state._spent()) >= STACK_BB*100:
                raise ValueError("Expected a non-all-in flop boundary")
            active.append((i, b, state, [0]*8))
    while active:
        check(deadline)
        views, pending = [], []
        for i, b, state, visits in active:
            while state.is_chance_node():
                state.apply_native_action(int(boards[i, len(state._cards)-4]))
            if state.is_terminal():
                results[i, b] = state.returns()[0]/100.
            else:
                views.append(state.decision_view())
                pending.append((i, b, state, visits))
        if not pending:
            break
        probs = predict(blueprint, model, views, desc[[b for _, b, _, _ in pending]])
        for (i, b, state, visits), v, row in zip(pending, views, probs):
            slot = 2*v.street+v.actor
            key = (i, slot, visits[slot])
            if key not in uniforms:
                uniforms[key] = rng.random()
            visits[slot] += 1
            draw = uniforms[key]*float(row.sum(dtype=float))
            action = int(np.searchsorted(np.cumsum(row, dtype=float), draw, side="right"))
            state.apply_action(action)
        active = pending
    if not np.isfinite(results).all() or np.abs(results).max() > STACK_BB:
        raise ArithmeticError("Invalid simulation settlement")
    return results


def rollout_batch(game, blueprint, model, tree, desc, cells, phase, seed, repeats, deadline):
    rng = np.random.default_rng([SEED, phase, seed, 71])
    holes, boards, signs = sample_cards(cells, rng, repeats)
    values = []
    for start in range(0, len(holes), 8):
        take = slice(start, start+8)
        values.append(simulate(game, blueprint, model, tree.paths, desc, holes[take],
                               boards[take], rng, deadline))
    # Control variate: subtract a check-down on the very same runout.
    # Its conditional expectation is restored from separate all-in simulations.
    residual = np.vstack(values)-signs[:, None]*tree.flop_bb
    return residual.reshape(len(cells), repeats, -1).mean(1).T


def payoffs(tree, signs, residual, repeats):
    """Shrink noisy cell-level betting effects toward row and column estimates.

    Each prefix has its own surface. The equity term is never shrunk. Pool
    across rival classes using physical combination frequencies. The constants
    are prespecified pseudo-counts, independent of match results.
    """
    if residual.shape != (len(tree.flop), N, N) or not np.isfinite(residual).all() or repeats <= 0:
        raise ValueError("Incomplete rollout matrix")
    mass = tree.joint
    weighted = residual*mass
    mean = weighted.sum((1, 2))[:, None, None]
    rows = weighted.sum(2, keepdims=True)/mass.sum(1)[:, None]
    cols = weighted.sum(1, keepdims=True)/mass.sum(0)
    pooled = mean + (rows+cols-2*mean)*(N*repeats)/(N*repeats+128)
    value = tree.flop_bb[:, None, None]*signs + (repeats*residual+128*pooled)/(repeats+128)
    return value.clip(-STACK_BB, STACK_BB)


def holdout_audit(tree, profile, reference, signs, fit, residual):
    """Independent paired evaluation at fixed strategies. Never select on this set."""
    raw = tree.flop_bb[:, None, None]*signs+residual
    out = {}
    for name, strategy in (("candidate", profile), ("initial", reference)):
        r = tree.reaches(strategy)[tree.flop]
        mass = r[:, 0, :, None]*r[:, 1, None, :]*tree.joint
        if not mass.sum() > 0:
            raise ArithmeticError("Profile never reaches a non-all-in flop")
        out[name] = dict(flop_probability=float(mass.sum()),
                         frozen_leaf_contribution_bb=float((mass*fit).sum()),
                         holdout_leaf_contribution_bb=float((mass*raw).sum()),
                         signed_difference_bb=float((mass*(fit-raw)).sum()))
    return out
