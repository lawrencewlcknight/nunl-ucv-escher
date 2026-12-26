"""Blind, blocker-aware sensitivity calculations for the P368 retrospective."""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np

from .modicum import HANDS, HAND_ARRAY, HAND_INDEX, native_from_code
from .preflop_equity import preflop_equity
from .strategic_features import rank_cards

PRE_SAMPLES = 2048
TILTS = {"stronger": 1., "much_stronger": 2., "bluff_heavy": -1.}


def valid(cards):
    return ~np.isin(HAND_ARRAY, cards).any(axis=1)


def normalize(weights, view):
    values = np.asarray(weights) * valid((*view.hole_cards, *view.board_cards))
    if (values < 0).any() or not np.isfinite(values).all() or values.sum() <= 0:
        raise ValueError("Invalid conditioned range")
    return values / values.sum()


@lru_cache(maxsize=128)
def strength(board):
    """Midrank in the public holding distribution at the action, without hero blockers."""
    legal = valid(board)
    hands = HAND_ARRAY[legal]
    if board:
        ranks = rank_cards(np.column_stack((hands, np.tile(board, (len(hands), 1)))))[0]
    else:
        ranks = np.asarray([preflop_equity(hand)[0] for hand in HANDS])
    ordered = np.sort(ranks)
    result = np.zeros(len(HANDS))
    result[legal] = (ordered.searchsorted(ranks) + ordered.searchsorted(ranks, side="right")) / len(ranks) - 1
    return result


def tilt(p, board, beta):
    # Adjust the odds of this observed raise against all other actions.
    factor = np.exp(beta * strength(board))
    return p * factor / (1 + p * (factor - 1))


def ranges(policy, view):
    """Tilt each observed opponent raise using only the cards at that raise."""
    beliefs = policy.beliefs
    state, reach = beliefs.at(view)
    base = reach[1-view.actor]
    panel = {name: base.copy() for name in TILTS}
    public = policy.game.new_initial_state()
    dummy = tuple(c for c in range(52) if c not in view.board_cards)[:4]
    dealt = iter(dummy + view.board_cards)
    for code in view.public_history:
        if code == 0:
            public.apply_native_action(next(dealt))
            continue
        native = native_from_code(code)
        if native >= 2 and public.current_player() != view.actor:
            prefix = public.decision_view()
            p = beliefs.likelihood(prefix, native)
            for name, beta in TILTS.items():
                q = tilt(p, prefix.board_cards, beta)
                panel[name] *= np.divide(q, p, out=np.ones_like(q), where=p > 0)
        public.apply_native_action(native)
    return state, {k: normalize(w, view) for k, w in dict(p368=base, **panel).items()}


def showdown(view, seed, samples=PRE_SAMPLES):
    """Equity and sampling variance of the mean per compatible opponent holding.

    Enumerate every postflop runout. Preflop sample independent uniform boards
    without replacement within a board, sharing draws across range hypotheses.
    """
    hole, board = view.hole_cards, view.board_cards
    mask = valid(hole + board)
    deck = np.asarray([i for i in range(52) if i not in hole + board], dtype=np.int16)
    mean, variance = np.zeros(len(HANDS)), np.zeros(len(HANDS))
    if board:
        runouts = np.asarray(list(combinations(deck, 5-len(board))), dtype=np.int16)
        n = np.zeros(len(HANDS), dtype=int)
        for batch in range(0, len(runouts), 32):
            cards = runouts[batch:batch+32]
            boards = np.column_stack((np.tile(board, (len(cards), 1)), cards))
            own = rank_cards(np.column_stack((np.tile(hole, (len(cards), 1)), boards)))[0]
            legal = np.array([mask & valid(c) for c in cards])
            rows, idx = np.nonzero(legal)
            other = rank_cards(np.column_stack((HAND_ARRAY[idx], boards[rows])))[0]
            np.add.at(mean, idx, (own[rows] > other) + .5 * (own[rows] == other))
            n += legal.sum(axis=0)
        count = {3: 990, 4: 44, 5: 1}[len(board)]
        if not (n[mask] == count).all():
            raise ArithmeticError("Incorrect chance weights")
        return mean / count, variance, count

    if samples < 2:
        raise ValueError("Need at least two preflop samples")
    random = np.random.default_rng(seed)
    indices = np.flatnonzero(mask)
    for batch in range(0, len(indices), 16):
        idx = indices[batch:batch+16]
        decks = np.repeat([deck[~np.isin(deck, HAND_ARRAY[i])] for i in idx], samples, axis=0)
        rows = np.arange(len(decks))
        for j in range(5):
            k = random.integers(j, 48, len(decks))
            decks[:, j], decks[rows, k] = decks[rows, k].copy(), decks[:, j].copy()
        own = rank_cards(np.column_stack((np.tile(hole, (len(decks), 1)), decks[:, :5])))[0]
        other = rank_cards(np.column_stack((np.repeat(HAND_ARRAY[idx], samples, axis=0), decks[:, :5])))[0]
        payoffs = ((own > other) + .5 * (own == other)).reshape(len(idx), samples)
        mean[idx] = payoffs.mean(axis=1)
        variance[idx] = payoffs.var(axis=1, ddof=1) / samples
    return mean, variance, samples


def all_in_values(view, facing, panel, response, seed, *, samples=PRE_SAMPLES):
    share, variance, count = showdown(view, seed, samples)
    price = view.to_call / (view.pot + view.to_call)
    rows = {}
    invested = view.contributions[view.actor] / 100
    for key, w in panel.items():
        calls = np.ones(len(HANDS)) if facing else response[key]
        joint = w * calls
        mass = float(joint.sum())
        if not 0 < mass <= 1 + 1e-10:
            raise ArithmeticError("Invalid conditional call mass")
        equity = float(joint @ share / mass)
        when_called = 400 * equity - 200
        net = mass * when_called + (1 - mass) * view.contributions[1-view.actor] / 100
        rows[key] = dict(equity_if_called=equity, called_probability=mass, net_bb=net,
                         vs_fold_bb=net + invested if view.to_call else None,
                         mc_se_bb=float(400 * np.sqrt(joint**2 @ variance)))
    return dict(facing=facing, pot_odds=price if facing else None, exact_enumeration=bool(view.street),
                boards_per_holding=count, by_range=rows)


def frozen_vectors(solver, view):
    """Integrate each root action under the completed local average profile.

    At a future hero node mix using the SAME hero row for all possible
    opponents. At an opponent node use their own row. No clairvoyant maxima.
    """
    seat = view.actor
    hero = HAND_INDEX[tuple(sorted(view.hole_cards))]

    def walk(node):
        if node.kind == "terminal":
            own, other = node.spent[seat] / 100, node.spent[1-seat] / 100
            if node.folder is not None:
                return -own if node.folder == seat else other
            groups = solver.kernels[node.board].groups
            return np.where(groups[hero] > groups, other,
                            np.where(groups[hero] < groups, -own, (other-own) * .5))
        result = np.zeros(len(HANDS))
        if node.kind == "chance":
            if len(node.children) != 48:
                raise ValueError("Incomplete local turn tree")
            for child in node.children.values():
                legal = solver.kernels[child.board].valid
                if legal[hero]:
                    result += legal * walk(child)
            return result / 44
        policy = solver._average(node)
        for i, action in enumerate(node.actions):
            prob = policy[hero, i] if node.player == seat else policy[:, i]
            result += prob * walk(node.children[action])
        return result

    return {view.action_menu[a]: np.broadcast_to(walk(node), (len(HANDS),)).copy()
            for a, node in solver.root.children.items()}
