"""Paired public-path importance sampling with all-hand conditional expectations.

The evaluator alone sees true strategy tables. The two agents use separate
beliefs and their own action commitments. Each path starts just before the
first turn action. A component with zero reach stays at zero.
"""
from __future__ import annotations

from functools import lru_cache
import numpy as np

from .game import STACK_CHIPS
from .modicum import HAND_ARRAY, HANDS
from .range_search import HandKernel


@lru_cache(maxsize=64)
def kernel(board):
    return HandKernel(board)


def not_blocked(reach, board):
    return reach * kernel(board).valid


def normalize(reach):
    mass = reach.sum(-1, keepdims=True)
    if (not np.isfinite(reach).all() or reach.min() < 0 or mass.min() <= 0):
        raise ValueError("Invalid private reach")
    return reach/mass


def joint_mass(r, k):
    return float(r[0] @ k.compatible_mass(r[1]))


def unit_values(board, other, actor):
    """Signed check-down in units of a matched blind, per own holding.

    At a turn root, exactly 44 rivers are legal for every disjoint pair.
    """
    if len(board) == 5:
        return kernel(board).showdown(other, player=actor, spent=(100, 100))
    result = np.zeros(len(HANDS))
    for card in range(52):
        if card not in board:
            result += kernel(board+(card,)).showdown(other, player=actor, spent=(100, 100))/44
    return result


def payoff_specs(view, hero):
    """Known fold return or matched investment for a hypothetical check-down."""
    fixed, stake = np.zeros((2, 7))
    actor = view.actor
    for a, amount in enumerate(view.native_actions):
        if amount is None:
            continue
        if amount == 0:
            fixed[a] = (-1 if actor == hero else 1)*view.contributions[actor]/100
        else:
            spent = list(view.contributions)
            spent[actor] = max(spent) if amount == 1 else amount
            stake[a] = (1 if actor == hero else -1)*min(spent)/100
    return fixed, stake


class PairedPath:
    """Arm order is candidate, control. Reach weights sum to two at each prefix.

    For public child a let p_i(a) be arm i's probability after integrating
    private deals, b_i(a) its probability times a check-down estimate. With
    w_i=P_i(prefix)/Q(prefix), sample q=sum_i w_i*p_i/2. Add
    w_i*(sum_a b_i(a)-b_i(sample)/q(sample)). Conditional expectation is zero.
    In a fold, showdown or called all-in that estimate is the exact payoff.
    """
    def __init__(self, board, reach, hero):
        self.board = tuple(board)
        if hero not in (0, 1) or len(self.board) not in (4, 5):
            raise ValueError("Invalid evaluator root")
        self.hero = hero
        r = np.asarray(reach, dtype=float)
        if r.shape != (2, len(HANDS)):
            raise ValueError("Expected two private reaches")
        r = normalize(not_blocked(r, self.board))
        if joint_mass(r, kernel(self.board)) <= 0:
            raise ValueError("No compatible deal")
        self.reach = np.stack([r, r])
        self.w = np.ones(2)
        self.action_cv = np.zeros(2)
        self.chance_cv = np.zeros(2)
        self.log = []
        self.raw = None

    def _sample(self, p, b, rng, *, chance, force=None):
        if self.raw is not None:
            raise ValueError("Path already settled")
        if (not np.isfinite([p, b]).all() or p.min() < -1e-10
                or not np.allclose(p[self.w > 0].sum(1), 1., atol=1e-8, rtol=0)):
            raise ArithmeticError("Invalid public probabilities")
        p = np.maximum(p, 0)
        q = (self.w @ p)/2
        q /= q.sum()
        a = int(rng.choice(len(q), p=q)) if force is None else int(force)
        if q[a] <= 0:
            raise ValueError("Zero proposal probability")
        value = self.w*b[:, a]/q[a]
        adjustment = self.w*b.sum(1)-value
        if chance:
            self.chance_cv += adjustment
        else:
            self.action_cv += adjustment
        self.w = self.w*p[:, a]/q[a]
        if abs(self.w.sum()-2) > 1e-7 or np.any(self.w > 2+1e-7):
            raise ArithmeticError("Unbalanced mixture")
        self.log.append(dict(kind="river" if chance else "action", choice=a, q=float(q[a]),
                             probabilities=p[:, a].tolist(), weight=self.w.tolist(),
                             correction=adjustment.tolist()))
        return a, value

    def action_moments(self, view, strategies):
        """Integrate over both seats' compatible holdings, never a dealt hand."""
        if tuple(view.board_cards) != self.board:
            raise ValueError("Mismatched public board")
        fixed, stake = payoff_specs(view, self.hero)
        actor, k = view.actor, kernel(self.board)
        p, b = np.zeros((2, 2, 7))
        for i in np.flatnonzero(self.w):
            table, r = strategies[i], self.reach[i]
            if (table.shape != (len(HANDS), 7) or not np.isfinite(table).all()
                    or table.min() < 0 or np.any(table[:, ~np.array(view.legal_mask, bool)])
                    or not np.allclose(table[k.valid].sum(1), 1., atol=1e-8, rtol=0)):
                raise ValueError("Invalid all-hand strategy")
            own, other = r[actor], r[1-actor]
            mass = own*k.compatible_mass(other)
            total = mass.sum()
            if total <= 0:
                raise ArithmeticError("Impossible private reach on a live branch")
            p[i] = mass @ table / total
            unit = own*unit_values(self.board, other, actor)
            b[i] = fixed*p[i]+stake*(unit @ table)/total
        return p, b

    def action(self, view, strategies, rng, *, force=None):
        p, b = self.action_moments(view, strategies)
        a, value = self._sample(p, b, rng, chance=False, force=force)
        self.log[-1].update(street=view.street, actor=view.actor, native=view.native_actions[a],
                            pot=view.pot)
        for i in np.flatnonzero(self.w):
            self.reach[i, view.actor] = normalize(self.reach[i, view.actor]*strategies[i][:, a])
        # A call equalises contributions. Two checks close the final round.
        # The engine tells the caller whether the action ends the hand.
        return a, value

    def chance_moments(self, stake):
        if len(self.board) != 4:
            raise ValueError("Expected a turn board")
        p, b = np.zeros((2, 2, 52))
        for i in np.flatnonzero(self.w):
            r = self.reach[i]
            total = 44*joint_mass(r, kernel(self.board))
            for card in range(52):
                if card not in self.board:
                    k = kernel(self.board+(card,))
                    mass = joint_mass(r, k)
                    if mass > 0:
                        p[i, card] = mass/total
                        b[i, card] = r[self.hero] @ k.showdown(
                            r[1-self.hero], player=self.hero, spent=(stake, stake))/total
        return p, b

    def river(self, stake, rng, *, force=None):
        if not 0 < stake < STACK_CHIPS:
            raise ValueError("All-in rivers must be integrated")
        p, b = self.chance_moments(stake)
        card, _ = self._sample(p, b, rng, chance=True, force=force)
        self.board += (card,)
        for i in np.flatnonzero(self.w):
            self.reach[i] = normalize(not_blocked(self.reach[i], self.board))
        return card

    def settle(self, value):
        if self.raw is not None or not self.log or self.log[-1]["kind"] != "action":
            raise ValueError("Invalid terminal observation")
        self.raw = value
        adjusted = value+self.action_cv+self.chance_cv
        if not np.isfinite(adjusted).all():
            raise ArithmeticError("Nonfinite estimate")
        return dict(returns_bb=adjusted.tolist(), raw_is_bb=value.tolist(),
                    delta_bb=float(adjusted[0]-adjusted[1]), unadjusted_delta_bb=float(value[0]-value[1]),
                    action_correction=self.action_cv.tolist(), chance_correction=self.chance_cv.tolist(),
                    path=self.log)


def expected_loss(path, view, action):
    """Expected negative part of terminal net winnings (positive bb lost).

    Use the terminal path weights, integrating ties as zero and, where
    appropriate, every possible all-in river. No clipping of noisy IS scores.
    """
    if view.native_actions[action] == 0:
        return path.w * (view.contributions[path.hero]/100 if view.actor == path.hero else 0.)
    stake = max(view.contributions)/100
    boards = [path.board] if len(path.board) == 5 else [
        path.board+(c,) for c in range(52) if c not in path.board]
    result = np.zeros(2)
    for i in np.flatnonzero(path.w):
        r = path.reach[i]
        total = joint_mass(r, kernel(path.board))*(44 if len(boards) > 1 else 1)
        for board in boards:
            k = kernel(board)
            # Sum strictly superior opposing hands. Ties are omitted.
            opp = r[1-path.hero]*k.valid
            hero = r[path.hero]*k.valid
            rank = k.groups
            R = k.rank_count
            above = np.bincount(rank, weights=opp, minlength=R)
            by_card = np.bincount(k._card_bins, weights=np.tile(opp, 2),
                                  minlength=52*R).reshape(52, R)
            def higher(a):
                return a.sum(-1, keepdims=True)-a.cumsum(-1)
            blocked = higher(by_card)
            net = higher(above)[rank]-blocked[HAND_ARRAY[:, 0], rank]-blocked[HAND_ARRAY[:, 1], rank]
            result[i] += hero @ np.maximum(0., net)
        result[i] *= stake*path.w[i]/total
    return result


def sampled_settlement(path, view, action, rng):
    """Noisy diagnostic only. Sample conditional holdings with common uniforms.

    The terminal public line is already fixed. Draws never enter any policy.
    """
    u, v, w = rng.random(3)
    scores = np.zeros(2)
    k = kernel(path.board)

    def select(mass, draw):
        c = mass.cumsum()
        if c[-1] <= 0:
            raise ArithmeticError("Empty terminal conditional")
        return int(np.searchsorted(c, min(np.nextafter(c[-1], 0.), draw*c[-1]), side="right"))

    for i in np.flatnonzero(path.w):
        if view.native_actions[action] == 0:
            scores[i] = payoff_specs(view, path.hero)[0][action]
            continue
        own, rival = path.reach[i, path.hero], path.reach[i, 1-path.hero]
        h = select(own*k.compatible_mass(rival), u)
        o = select(rival*(~np.isin(HAND_ARRAY, HAND_ARRAY[h]).any(1)), v)
        board = path.board
        if len(board) == 4:
            valid = sorted(set(range(52))-set(board)-set(HANDS[h])-set(HANDS[o]))
            board += (valid[int(44*w)],)
        g = kernel(board).groups
        scores[i] = np.sign(int(g[h])-int(g[o]))*max(view.contributions)/100
    return float((scores*path.w) @ [1., -1.])
