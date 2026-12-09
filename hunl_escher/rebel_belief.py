"""Public-belief value and policy networks for full-range ReBeL experiments.

The public-belief state (PBS) contains public poker state and two factored
ranges, never the observed private deal. Both distributions are public inputs;
all 1,326 own holdings retain individual predictions. Values are conditional
own-seat total returns in big blinds, not counterfactual reach-weighted values.

The raw evaluator is suitable for bootstrapping. Deployment calibration and
out-of-distribution acceptance belong to a separate validated wrapper. Safe
exports contain checksummed numeric NPZ arrays and JSON metadata only.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .game import DecisionView, DEFAULT_ACTION_MENU, STACK_CHIPS, validate_action_menu
from .modicum import HAND_ARRAY, HAND_INDEX, HANDS, rebuild_public
from .strategic_features import rank_cards

H = len(HANDS)
MAX_VALUE_BB = STACK_CHIPS / 100.
HISTORY_SLOTS = 256
FEATURE_VERSION = "rebel_pbs_full_ranges_own_cards_v1"
_CARD_HANDS = np.stack([np.flatnonzero((HAND_ARRAY == card).any(axis=1)) for card in range(52)])
_HAND_ONEHOT = np.zeros((H, 52), dtype=np.float32)
_HAND_ONEHOT[np.arange(H)[:, None], HAND_ARRAY] = 1
_HAND_ONEHOT.flags.writeable = False
_WINDOWS = np.asarray([0x100F, *(31 << start for start in range(9))])
_BIT_COUNTS = np.asarray([value.bit_count() for value in range(8192)])
_HAS_STRAIGHT = ((np.arange(8192)[:, None] & _WINDOWS) == _WINDOWS).any(axis=1)
PUBLIC_FEATURE_SIZE = 156 + HISTORY_SLOTS + 9 + 2 + 3 + 4 + 14 + 1 + 49
HAND_FEATURE_SIZE = 52 + 7 + 9 + 5 + 1 + 3 + 5


def _cards(cards, counts):
    cards = tuple(cards)
    if (len(cards) not in counts or len(set(cards)) != len(cards)
            or any(not isinstance(c, (int, np.integer)) or isinstance(c, bool)
                   or not 0 <= c < 52 for c in cards)):
        raise ValueError("Invalid visible cards")
    return tuple(map(int, cards))


def _amounts(values):
    values = tuple(values)
    if (len(values) != 2 or any(not isinstance(v, (int, np.integer)) or isinstance(v, bool)
                               or not 0 <= v <= STACK_CHIPS for v in values)):
        raise ValueError("Expected two public chip amounts")
    return tuple(map(int, values))


def blocker_mass(weights, board=()):
    """For each own holding, exact algebraic mass of compatible opponents."""
    board = _cards(board, (0, 3, 4, 5))
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (H,) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Expected a finite nonnegative full private range")
    valid = ~np.isin(HAND_ARRAY, board).any(axis=1)
    weights = weights * valid
    by_card = weights[_CARD_HANDS].sum(axis=1)
    mass = weights.sum() - by_card[HAND_ARRAY[:, 0]] - by_card[HAND_ARRAY[:, 1]] + weights
    # Exact integer support counts avoid cancellation creating positive mass
    # for a hand whose every possible opponent is blocked.
    support = (weights > 0).astype(np.int32)
    by_support = support[_CARD_HANDS].sum(axis=1)
    support_count = support.sum() - by_support[HAND_ARRAY[:, 0]] - by_support[HAND_ARRAY[:, 1]] + support
    return np.where(valid & (support_count > 0), np.maximum(mass, 0.), 0.)


@dataclass(frozen=True, eq=False)
class PBS:
    """An immutable public state and canonical factored private ranges.

    ``phase='chance'`` means before the next public street is dealt, with no
    future card revealed. Partial flop dealing and terminal states are not
    neural query points. Range scale is immaterial and is removed on entry.
    """
    board_cards: tuple[int, ...]
    public_history: tuple[float, ...]
    contributions: tuple[int, int]
    street_start: tuple[int, int]
    phase: str
    actor: int
    ranges: np.ndarray
    min_raise_to: int | None = None
    max_raise_to: int | None = None
    native_actions: tuple[int | None, ...] = (None,) * 7
    action_menu: tuple[str, ...] = DEFAULT_ACTION_MENU

    def __post_init__(self):
        board = _cards(self.board_cards, (0, 3, 4, 5))
        history = tuple(float(x) for x in self.public_history)
        if (len(history) > HISTORY_SLOTS or any(not math.isfinite(x)
                or (x not in (-1., -.5, 0.) and not 0 < x <= 1) for x in history)):
            raise ValueError("Invalid public history")
        contributions, street_start = _amounts(self.contributions), _amounts(self.street_start)
        if any(a > b for a, b in zip(street_start, contributions)):
            raise ValueError("Street start exceeds contribution")
        menu = validate_action_menu(self.action_menu)
        native = tuple(self.native_actions)
        if len(native) != len(menu) or any(a is not None and (not isinstance(a, (int, np.integer))
                or isinstance(a, bool) or not 0 <= a <= STACK_CHIPS) for a in native):
            raise ValueError("Invalid public native action menu")
        if self.phase not in ("decision", "chance"):
            raise ValueError("PBS phase must be decision or chance")
        if not isinstance(self.actor, (int, np.integer)) or isinstance(self.actor, bool):
            raise ValueError("PBS actor must be an integer seat or chance marker")
        if self.phase == "chance":
            if (self.actor != -1 or len(board) == 5 or contributions[0] != contributions[1]
                    or any(a is not None for a in native)
                    or self.min_raise_to is not None or self.max_raise_to is not None):
                raise ValueError("Chance PBS must precede a new public street")
        elif self.actor not in (0, 1) or not any(a is not None for a in native):
            raise ValueError("Decision PBS needs an actor and legal actions")
        if (self.min_raise_to is None) != (self.max_raise_to is None):
            raise ValueError("Both raise bounds must be present together")
        if self.min_raise_to is not None and (any(not isinstance(value, (int, np.integer))
                or isinstance(value, bool) for value in (self.min_raise_to, self.max_raise_to))
                or not 2 <= self.min_raise_to <= self.max_raise_to <= STACK_CHIPS):
            raise ValueError("Invalid public raise bounds")
        valid = ~np.isin(HAND_ARRAY, board).any(axis=1)
        ranges = np.array(self.ranges, dtype=np.float64, copy=True)
        if ranges.shape != (2, H) or not np.isfinite(ranges).all() or (ranges < 0).any():
            raise ValueError("PBS requires two finite nonnegative full private ranges")
        ranges[:, ~valid] = 0.
        scale = ranges.sum(axis=1)
        if (scale <= 0).any():
            raise ValueError("PBS ranges need positive board-compatible mass")
        ranges /= scale[:, None]
        compatible = np.stack((blocker_mass(ranges[1], board), blocker_mass(ranges[0], board)))
        joint = float(ranges[0] @ compatible[0])
        if not math.isfinite(joint) or joint <= 0:
            raise ValueError("PBS has no compatible private deal")
        marginals = ranges * compatible / joint
        for array in (ranges, compatible, marginals, valid):
            array.flags.writeable = False
        object.__setattr__(self, "board_cards", board)
        object.__setattr__(self, "public_history", history)
        object.__setattr__(self, "contributions", contributions)
        object.__setattr__(self, "street_start", street_start)
        object.__setattr__(self, "action_menu", menu)
        object.__setattr__(self, "native_actions", tuple(None if a is None else int(a) for a in native))
        object.__setattr__(self, "ranges", ranges)
        object.__setattr__(self, "_compatible", compatible)
        object.__setattr__(self, "_marginals", marginals)
        object.__setattr__(self, "_valid", valid)
        object.__setattr__(self, "_joint_mass", joint)

    @classmethod
    def from_state(cls, state, reach):
        if state.is_terminal() or len(state._cards) < 4:
            raise ValueError("PBS requires public play after private dealing")
        board = tuple(state._cards[4:])
        if state.is_chance_node():
            return cls(board, tuple(state._public_history), tuple(state._spent()),
                tuple(state._street_start), "chance", -1, reach,
                native_actions=(None,) * len(state.get_game().action_menu),
                action_menu=tuple(state.get_game().action_menu))
        view = state.decision_view()
        return cls(view.board_cards, view.public_history, view.contributions,
            tuple(a - b for a, b in zip(view.contributions, view.street_contributions)),
            "decision", view.actor, reach, view.min_raise_to, view.max_raise_to,
            view.native_actions, view.action_menu)

    @property
    def reach(self):
        return self.ranges

    @property
    def board(self):
        return self.board_cards

    @property
    def street(self):
        return 0 if not self.board_cards else len(self.board_cards) - 2

    @property
    def joint_mass(self):
        return self._joint_mass

    @property
    def valid(self):
        return self._valid

    @property
    def legal_actions(self):
        return tuple(sorted(a for a in self.native_actions if a is not None))

    def compatible_mass(self):
        return self._compatible

    def marginals(self):
        return self._marginals

    def with_reach(self, reach):
        return replace(self, ranges=reach)

    def decision_view(self, hand):
        if self.phase != "decision":
            raise ValueError("A chance PBS has no decision view")
        if isinstance(hand, (int, np.integer)) and not isinstance(hand, bool):
            if not 0 <= hand < H:
                raise ValueError("Invalid hand index")
            hand = HANDS[int(hand)]
        hand = _cards(hand, (2,))
        if set(hand) & set(self.board_cards):
            raise ValueError("Hand overlaps public board")
        return DecisionView(self.actor, self.actor, self.street, hand, self.board_cards,
            self.contributions, tuple(a - b for a, b in zip(self.contributions, self.street_start)),
            tuple(STACK_CHIPS - a for a in self.contributions), sum(self.contributions),
            max(self.contributions) - self.contributions[self.actor], self.min_raise_to,
            self.max_raise_to, tuple(int(a is not None) for a in self.native_actions),
            self.native_actions, self.public_history, self.action_menu)

    view = decision_view

    def to_state(self, game):
        if tuple(game.action_menu) != self.action_menu:
            raise ValueError("PBS and game action menus differ")
        h0 = int(np.flatnonzero((self.ranges[0] > 0) & (self._compatible[0] > 0))[0])
        other = (self.ranges[1] > 0) & ~np.isin(HAND_ARRAY, HAND_ARRAY[h0]).any(axis=1)
        h1 = int(np.flatnonzero(other)[0])
        state = rebuild_public(game, self.public_history, self.board_cards, (HANDS[h0], HANDS[h1]))
        # Reject an inconsistent public descriptor instead of reconstructing a
        # state whose economic/phase information silently disagrees.
        rebuilt = PBS.from_state(state, self.ranges)
        if rebuilt.public_dict() != self.public_dict():
            raise ValueError("PBS public history does not reconstruct its context")
        return state

    def public_dict(self):
        return dict(board_cards=list(self.board_cards), public_history=list(self.public_history),
            contributions=list(self.contributions), street_start=list(self.street_start),
            phase=self.phase, actor=self.actor, min_raise_to=self.min_raise_to,
            max_raise_to=self.max_raise_to, native_actions=list(self.native_actions),
            action_menu=list(self.action_menu))

    def to_dict(self):
        return {**self.public_dict(), "ranges": self.ranges.tolist()}

    @classmethod
    def from_dict(cls, value):
        expected = {"board_cards", "public_history", "contributions", "street_start", "phase", "actor",
                    "min_raise_to", "max_raise_to", "native_actions", "action_menu", "ranges"}
        if not isinstance(value, dict) or set(value) != expected:
            raise ValueError("PBS serialization contains unsupported fields")
        return cls(**value)

    def support_summary(self):
        """Observable descriptors for held-out support/OOD calibration."""
        entropy = -(self.ranges * np.log(np.maximum(self.ranges, 1e-300))).sum(axis=1)
        return dict(phase=self.phase, street=self.street, actor=self.actor,
            pot_bb=sum(self.contributions) / 100., history_length=len(self.public_history),
            joint_compatible_mass=self.joint_mass,
            range_ess=(1. / np.square(self.ranges).sum(axis=1)).tolist(),
            range_max_probability=self.ranges.max(axis=1).tolist(), range_entropy=entropy.tolist(),
            range_positive_hands=(self.ranges > 0).sum(axis=1).tolist())

    def __eq__(self, other):
        return (isinstance(other, PBS) and self.public_dict() == other.public_dict()
                and np.allclose(self.ranges, other.ranges, rtol=1e-14, atol=0.))


def conditional_values(counterfactual_values, reach, board=()):
    """Convert CF values to conditional values using original opponent reach.

    A zero opponent-compatible mass gives zero, never a fabricated value.
    This conversion does not normalize reach before dividing.
    """
    cf, reach = np.asarray(counterfactual_values, float), np.asarray(reach, float)
    if cf.shape != (2, H) or reach.shape != (2, H) or not np.isfinite(cf).all():
        raise ValueError("Expected two full arrays of CF values and reach")
    mass = np.stack((blocker_mass(reach[1], board), blocker_mass(reach[0], board)))
    return np.divide(cf, mass, out=np.zeros_like(cf), where=mass > 0)


def _public_features(pbs):
    board = np.zeros((3, 52), dtype=np.float32)
    for channel, cards in enumerate((pbs.board_cards[:3], pbs.board_cards[3:4], pbs.board_cards[4:5])):
        board[channel, list(cards)] = 1
    history = np.zeros(HISTORY_SLOTS, dtype=np.float32)
    history[:len(pbs.public_history)] = pbs.public_history
    amounts = (*pbs.contributions, *pbs.street_start,
               *(STACK_CHIPS - a for a in pbs.contributions),
               pbs.min_raise_to or 0, pbs.max_raise_to or 0,
               max(pbs.contributions) - pbs.contributions[pbs.actor] if pbs.actor >= 0 else 0)
    native = [a if a is not None and a >= 2 else 0 for a in pbs.native_actions]
    # The pinned seven action names remain identifiable even for a reordered
    # or restricted menu. Dynamic off-menu raises have separate action features.
    menu_native, legal, names = np.zeros(7), np.zeros(7), np.zeros((7, 7))
    for i, name in enumerate(pbs.action_menu):
        menu_native[i], legal[i] = native[i] / STACK_CHIPS, pbs.native_actions[i] is not None
        names[i, DEFAULT_ACTION_MENU.index(name)] = 1
    return np.concatenate((board.ravel(), history, np.asarray(amounts) / STACK_CHIPS,
        np.eye(2)[int(pbs.phase == "chance")], np.eye(3)[pbs.actor + 1], np.eye(4)[pbs.street],
        menu_native, legal, [len(pbs.public_history) / HISTORY_SLOTS], names.ravel())).astype(np.float32)


@lru_cache(maxsize=96)
def _hand_features(board):
    """Batched own/public hand features; no hidden opponent is observed."""
    board = _cards(board, (0, 3, 4, 5))
    features = np.zeros((H, HAND_FEATURE_SIZE), dtype=np.float32)
    features[:, :52] = _HAND_ONEHOT
    hr = HAND_ARRAY // 4 + 2
    hole_mask = (1 << (hr[:, 0] - 2)) | (1 << (hr[:, 1] - 2))
    pair = hr[:, 0] == hr[:, 1]
    features[:, 52:59] = np.column_stack((hr.max(axis=1) / 14., hr.min(axis=1) / 14., pair,
        HAND_ARRAY[:, 0] % 4 == HAND_ARRAY[:, 1] % 4, abs(hr[:, 0] - hr[:, 1]) / 12.,
        ((hole_mask[:, None] & _WINDOWS) == hole_mask[:, None]).any(axis=1) & ~pair,
        (hr >= 10).mean(axis=1)))
    if board:
        valid = ~np.isin(HAND_ARRAY, board).any(axis=1)
        ids = np.flatnonzero(valid)
        hands = HAND_ARRAY[ids]
        visible = np.column_stack((hands, np.broadcast_to(board, (len(ids), len(board)))))
        ranks, categories, kickers = rank_cards(visible)
        features[ids, 59 + categories] = 1
        features[ids, 68:73] = kickers / 14.
        features[ids, 73] = 1
        _, groups = np.unique(ranks, return_inverse=True)
        size = int(groups.max()) + 1
        counts = np.bincount(groups, minlength=size)
        by_card = np.bincount(np.concatenate((hands[:, 0] * size + groups, hands[:, 1] * size + groups)),
                             minlength=52 * size).reshape(52, size)
        prefix = np.concatenate(([0], np.cumsum(counts)))
        card_prefix = np.column_stack((np.zeros(52), np.cumsum(by_card, axis=1)))
        a, b = hands.T
        wins = prefix[groups] - card_prefix[a, groups] - card_prefix[b, groups]
        ties = counts[groups] - by_card[a, groups] - by_card[b, groups] + 1
        features[ids, 74:77] = np.column_stack((wins, ties, wins + .5 * ties)) / math.comb(50 - len(board), 2)
        rank_counts = np.eye(13, dtype=np.int8)[visible // 4].sum(axis=1)
        suit_counts = np.eye(4, dtype=np.int8)[visible % 4].sum(axis=1)
        masks = ((rank_counts > 0) * (1 << np.arange(13))).sum(axis=1)
        max_suit = suit_counts.max(axis=1)
        windows = _BIT_COUNTS[masks[:, None] & _WINDOWS].max(axis=1)
        possible_straight = _HAS_STRAIGHT[masks[:, None] | (1 << np.arange(13))]
        straight_outs = ((4 - rank_counts) * possible_straight).sum(axis=1) * ~_HAS_STRAIGHT[masks]
        flush_outs = ((13 - suit_counts) * (suit_counts == 4)).sum(axis=1) * (max_suit < 5)
        can_draw = len(board) < 5
        backdoor = ((suit_counts == 3).sum(axis=1) * math.comb(10, 2) / math.comb(47, 2)
                    * (max_suit == 3)) if len(board) == 3 else np.zeros(len(ids))
        features[ids, 77:82] = np.column_stack((max_suit / 7., windows / 5.,
            straight_outs / (50 - len(board)) * can_draw, flush_outs / (50 - len(board)) * can_draw, backdoor))
        features[~valid] = 0
    features.flags.writeable = False
    return features


def _action_features(pbs, actions):
    if pbs.phase != "decision":
        raise ValueError("Policy queries require a decision PBS")
    actions = tuple(actions)
    if not actions or len(set(actions)) != len(actions):
        raise ValueError("Expected unique nonempty native actions")
    result = []
    for action in actions:
        if not isinstance(action, (int, np.integer)) or isinstance(action, bool):
            raise ValueError("Native actions must be integer chip actions")
        if action < 2:
            if action not in pbs.legal_actions:
                raise ValueError("Illegal fold/check/call action")
        elif pbs.min_raise_to is None or not pbs.min_raise_to <= action <= pbs.max_raise_to:
            raise ValueError("Raise is outside native legal bounds")
        spent = pbs.contributions[pbs.actor]
        call = max(pbs.contributions) - spent
        increment = (max(pbs.contributions) - spent if action == 1 else
                     max(0, int(action) - spent) if action >= 2 else 0)
        opponent_call = max(0, int(action) - pbs.contributions[1 - pbs.actor]) if action >= 2 else 0
        pot = sum(pbs.contributions)
        result.append((action == 0, action == 1, action >= 2,
            action >= 2 and action == pbs.max_raise_to,
            int(action) / STACK_CHIPS if action >= 2 else 0,
            increment / STACK_CHIPS, opponent_call / STACK_CHIPS,
            increment / max(1, pot + increment),
            opponent_call / max(1, pot + increment + opponent_call),
            max(0, increment - call) / max(1, STACK_CHIPS - spent)))
    return np.asarray(result, dtype=np.float32)


class _BeliefNet(nn.Module):
    def __init__(self, hidden_size, hand_hidden):
        super().__init__()
        self.public_range = nn.Sequential(nn.Linear(PUBLIC_FEATURE_SIZE + 2 * H, hidden_size),
            nn.LayerNorm(hidden_size), nn.GELU(), nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size), nn.GELU(), nn.Linear(hidden_size, hand_hidden))
        self.hand = nn.Linear(HAND_FEATURE_SIZE + 6, hand_hidden)
        self.hand_merge = nn.Sequential(nn.LayerNorm(hand_hidden), nn.GELU(),
                                       nn.Linear(hand_hidden, hand_hidden), nn.LayerNorm(hand_hidden), nn.GELU())
        self.value = nn.Linear(hand_hidden, 2)
        self.action = nn.Sequential(nn.Linear(10, hand_hidden), nn.LayerNorm(hand_hidden), nn.GELU(),
                                    nn.Linear(hand_hidden, hand_hidden))
        self.action_bias = nn.Linear(10, 1)
        self.hand_hidden = hand_hidden

    def latent(self, context, hand):
        return self.hand_merge(self.hand(hand) + self.public_range(context)[:, None, :])

    def values(self, latent, marginals, mask):
        raw = torch.tanh(self.value(latent)).transpose(1, 2) * MAX_VALUE_BB
        raw = raw.masked_fill(~mask, 0.)
        correction = .5 * (raw * marginals).sum(dim=(1, 2), keepdim=True)
        # Common centering enforces sum_p E[v_p]=0. Common rescaling preserves
        # that identity while retaining the hard utility bound after centering.
        values = (raw - correction) / (1. + correction.abs() / MAX_VALUE_BB)
        return values.masked_fill(~mask, 0.)

    def policy(self, latent, actions):
        embeddings = self.action(actions)
        logits = torch.einsum("bhd,bad->bha", latent, embeddings) / math.sqrt(self.hand_hidden)
        logits = logits + self.action_bias(actions).transpose(1, 2)
        return torch.softmax(logits, dim=-1)


@dataclass(frozen=True)
class BeliefTarget:
    pbs: PBS
    values: np.ndarray | None = None
    policy_actions: tuple[int, ...] = ()
    policy: np.ndarray | None = None
    value_weights: np.ndarray | None = None


def _target(value):
    if isinstance(value, dict):
        value = dict(value)
        if "actions" in value and "policy_actions" not in value:
            value["policy_actions"] = value.pop("actions")
        value = BeliefTarget(**value)
    if not isinstance(value, BeliefTarget) or not isinstance(value.pbs, PBS):
        raise ValueError("Expected a BeliefTarget with a public-belief state")
    if value.values is None and value.policy is None:
        raise ValueError("Target must contain values or policy probabilities")
    if value.values is not None:
        values = np.asarray(value.values, dtype=np.float32)
        # Importance-weighted sampled public-chance estimates can exceed the
        # physical bound while remaining unbiased for an expectation inside
        # it. Keep those labels intact; only model outputs are hard bounded.
        if values.shape != (2, H) or not np.isfinite(values).all():
            raise ValueError("Values must be finite conditional seat returns in bb")
    else:
        values = None
    weights = value.pbs.compatible_mass() if value.value_weights is None else np.asarray(value.value_weights, dtype=float)
    if weights.shape != (2, H) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Value weights must be finite nonnegative full-hand weights")
    weights = weights * (value.pbs.compatible_mass() > 0)
    if values is not None and weights.sum() <= 0:
        raise ValueError("Value targets need positive compatible weight")
    policy = None
    actions = tuple(value.policy_actions)
    if value.policy is not None:
        _action_features(value.pbs, actions)
        policy = np.asarray(value.policy, dtype=np.float32)
        if (policy.shape != (H, len(actions)) or not np.isfinite(policy).all() or (policy < 0).any()
                or not np.allclose(policy[value.pbs.valid].sum(axis=1), 1., atol=1e-5)):
            raise ValueError("Policy target must contain normalized probabilities for every valid holding")
    elif actions:
        raise ValueError("Policy actions were supplied without policy probabilities")
    return BeliefTarget(value.pbs, values, actions, policy, np.asarray(weights, dtype=np.float32))


class ReBeLBeliefModel:
    """Independent GeLU/LayerNorm PBS network; never modifies P368 weights."""
    def __init__(self, *, hidden_size=128, hand_hidden=64, seed=0):
        if int(hidden_size) < 1 or int(hand_hidden) < 1:
            raise ValueError("Network widths must be positive")
        self.hidden_size, self.hand_hidden, self.seed = int(hidden_size), int(hand_hidden), int(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.model = _BeliefNet(self.hidden_size, self.hand_hidden)
        self.model.eval()
        self._optimizer = None
        self.training_metadata = {}
        self.support_metadata = {}
        self.calibration = {"status": "unvalidated", "groups": {}}

    def _inputs(self, pbss):
        if not all(isinstance(pbs, PBS) for pbs in pbss):
            raise ValueError("Network inputs must be public-belief states")
        context, hands, marginals, masks = [], [], [], []
        for pbs in pbss:
            # sqrt is invertible on probabilities, so flattening retains every
            # range coordinate. The scale keeps diffuse ranges near unit size.
            context.append(np.concatenate((_public_features(pbs), np.sqrt(H * pbs.ranges).ravel())))
            local = np.column_stack((np.sqrt(H * pbs.ranges).T, pbs.compatible_mass().T,
                                     np.sqrt(H * pbs.marginals()).T))
            hands.append(np.column_stack((_hand_features(pbs.board_cards), local)))
            marginals.append(pbs.marginals())
            masks.append(pbs.compatible_mass() > 0)
        return (torch.tensor(np.asarray(context), dtype=torch.float32),
                torch.tensor(np.asarray(hands), dtype=torch.float32),
                torch.tensor(np.asarray(marginals), dtype=torch.float32),
                torch.tensor(np.asarray(masks), dtype=torch.bool))

    def values(self, pbs):
        return self.many_values([pbs])[0]

    def many_values(self, pbss, *, batch_size=16):
        pbss = list(pbss)
        result = np.empty((len(pbss), 2, H), dtype=np.float64)
        with torch.inference_mode():
            for offset in range(0, len(pbss), batch_size):
                context, hand, marginals, mask = self._inputs(pbss[offset:offset + batch_size])
                latent = self.model.latent(context, hand)
                result[offset:offset + batch_size] = self.model.values(latent, marginals, mask).numpy()
        # Restore the same consistency identity in double precision after the
        # float32 network computation and transfer to NumPy.
        for values, pbs in zip(result, pbss):
            correction = .5 * float(np.sum(values * pbs.marginals()))
            values -= correction
            values /= 1. + abs(correction) / MAX_VALUE_BB
            values[pbs.compatible_mass() <= 0] = 0.
        return result

    def policy(self, pbs, actions):
        return self.many_policy([pbs], [actions])[0]

    def many_policy(self, pbss, actions):
        pbss, actions = list(pbss), list(actions)
        if len(pbss) != len(actions):
            raise ValueError("Mismatched PBS and policy action batches")
        result = []
        # Action counts vary; use homogeneous batches while preserving order.
        grouped = {}
        for index, (pbs, native) in enumerate(zip(pbss, actions)):
            features = _action_features(pbs, native)
            grouped.setdefault(len(features), []).append((index, pbs, features))
        result = [None] * len(pbss)
        with torch.inference_mode():
            for group in grouped.values():
                for offset in range(0, len(group), 16):
                    chunk = group[offset:offset + 16]
                    context, hand, _, _ = self._inputs([row[1] for row in chunk])
                    action_features = torch.tensor(np.stack([row[2] for row in chunk]), dtype=torch.float32)
                    values = self.model.policy(self.model.latent(context, hand), action_features).numpy().astype(np.float64)
                    for row, (index, pbs, _) in zip(values, chunk):
                        row[~pbs.valid] = 0.
                        result[index] = row
        return result

    @staticmethod
    def support_summary(pbs):
        return pbs.support_summary()

    def fit(self, targets, policy_examples=None, *, epochs=8, batch_size=8, lr=1e-3,
            value_coefficient=1., policy_coefficient=1., huber_delta_bb=10., value_scale='pot',
            seed=0, deadline=None):
        """Fit conditional values and all-hand policy probabilities.

        By default each value error is divided by max(1, public pot in bb),
        aligning value loss with pot-relative calibration. The Huber transition
        remains ``huber_delta_bb`` in utility units. ``value_scale='stack'`` or
        a positive fixed bb scale is available for controlled ablations.
        """
        targets = [_target(target) for target in targets]
        if policy_examples is not None:
            targets.extend(_target(target) for target in policy_examples)
        if (not targets or epochs < 1 or batch_size < 1 or lr <= 0 or huber_delta_bb <= 0
                or value_coefficient < 0 or policy_coefficient < 0):
            raise ValueError("Invalid belief-network training inputs/settings")
        if not (value_scale in ('pot', 'stack') if isinstance(value_scale, str) else
                isinstance(value_scale, (int, float)) and not isinstance(value_scale, bool)
                and math.isfinite(value_scale) and value_scale > 0):
            raise ValueError("value_scale must be pot, stack, or a positive fixed bb scale")
        if self._optimizer is None:
            self._optimizer = torch.optim.Adam(self.model.parameters(), lr=float(lr))
        for group in self._optimizer.param_groups:
            group['lr'] = float(lr)
        rng = np.random.default_rng(seed)
        losses, value_losses, policy_losses = [], [], []
        stopped = False
        self.model.train()
        for _ in range(int(epochs)):
            order = rng.permutation(len(targets))
            for offset in range(0, len(targets), int(batch_size)):
                if deadline is not None and time.monotonic() >= deadline:
                    stopped = True
                    break
                batch = [targets[int(i)] for i in order[offset:offset + int(batch_size)]]
                context, hand, marginal, mask = self._inputs([target.pbs for target in batch])
                latent = self.model.latent(context, hand)
                predictions = self.model.values(latent, marginal, mask)
                value_terms, policy_terms = [], []
                for index, target in enumerate(batch):
                    if target.values is not None:
                        expected = torch.tensor(target.values, dtype=torch.float32)
                        weight = torch.tensor(target.value_weights, dtype=torch.float32)
                        scale = (max(1., sum(target.pbs.contributions) / 100.) if value_scale == 'pot'
                                 else MAX_VALUE_BB if value_scale == 'stack' else float(value_scale))
                        errors = F.huber_loss(predictions[index] / scale, expected / scale,
                            reduction='none', delta=huber_delta_bb / scale)
                        value_terms.append((errors * weight).sum() / weight.sum())
                    if target.policy is not None:
                        action = torch.tensor(_action_features(target.pbs, target.policy_actions)[None], dtype=torch.float32)
                        prediction = self.model.policy(latent[index:index + 1], action)[0]
                        expected = torch.tensor(target.policy, dtype=torch.float32)
                        weight = torch.tensor(target.pbs.compatible_mass()[target.pbs.actor], dtype=torch.float32)
                        row_errors = (prediction - expected).square().mean(dim=-1)
                        policy_terms.append((row_errors * weight).sum() / weight.sum())
                value_loss = torch.stack(value_terms).mean() if value_terms else predictions.sum() * 0.
                policy_loss = torch.stack(policy_terms).mean() if policy_terms else predictions.sum() * 0.
                loss = value_coefficient * value_loss + policy_coefficient * policy_loss
                self._optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 5.)
                self._optimizer.step()
                losses.append(float(loss.detach()))
                value_losses.append(float(value_loss.detach()))
                policy_losses.append(float(policy_loss.detach()))
            if stopped:
                break
        self.model.eval()
        self.calibration = {"status": "unvalidated", "groups": {}}
        self.training_metadata['updates'] = int(self.training_metadata.get('updates', 0)) + len(losses)
        self.training_metadata['target_count_last_fit'] = len(targets)
        self.training_metadata['loss_contract'] = dict(value='Huber', value_scale=value_scale,
            huber_delta_bb=float(huber_delta_bb), value_coefficient=float(value_coefficient),
            policy='probability_MSE', policy_coefficient=float(policy_coefficient),
            hand_weighting='opponent_compatible_mass_including_zero_own_reach')
        return dict(loss=float(np.mean(losses)) if losses else None,
            value_loss=float(np.mean(value_losses)) if value_losses else None,
            policy_loss=float(np.mean(policy_losses)) if policy_losses else None,
            samples=len(targets), updates=len(losses), stopped_deadline=stopped, value_scale=value_scale)

    def calibrate(self, targets):
        """Empirical per-street/phase validation; no automatic production approval."""
        targets = [_target(target) for target in targets]
        groups = {}
        for target in targets:
            key = f"{target.pbs.phase}_{target.pbs.street}"
            group = groups.setdefault(key, {'value_errors': [], 'policy_errors': [], 'count': 0})
            group['count'] += 1
            if target.values is not None:
                residual = self.values(target.pbs) - target.values
                weights = target.value_weights
                group['value_errors'].append((float(np.sum(weights * residual ** 2) / weights.sum()),
                    float(np.sum(weights * residual) / weights.sum()),
                    float(np.max(np.abs(residual[weights > 0])))))
            if target.policy is not None:
                error = np.square(self.policy(target.pbs, target.policy_actions) - target.policy).mean(axis=1)
                weights = target.pbs.compatible_mass()[target.pbs.actor]
                group['policy_errors'].append(float(np.sum(error * weights) / weights.sum()))
        report = {}
        for key, group in groups.items():
            values = np.asarray(group['value_errors'])
            report[key] = dict(samples=group['count'], value_samples=len(values),
                value_rmse_bb=float(np.sqrt(values[:, 0].mean())) if len(values) else None,
                value_bias_bb=float(values[:, 1].mean()) if len(values) else None,
                value_max_absolute_error_bb=float(values[:, 2].max()) if len(values) else None,
                policy_mse=float(np.mean(group['policy_errors'])) if group['policy_errors'] else None)
        self.calibration = dict(status='empirical_heldout', groups=report)
        return dict(self.calibration)

    def save(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        arrays = {key: value.detach().cpu().numpy() for key, value in self.model.state_dict().items()}
        np.savez_compressed(path / 'arrays.npz', **arrays)
        metadata = dict(format='hunl_rebel_belief_v1', feature_version=FEATURE_VERSION,
            hand_order='lexicographic_combinations_range52_choose2', hands=H,
            public_feature_size=PUBLIC_FEATURE_SIZE, hand_feature_size=HAND_FEATURE_SIZE,
            history_slots=HISTORY_SLOTS, hidden_size=self.hidden_size, hand_hidden=self.hand_hidden,
            seed=self.seed, value_units='conditional_own_seat_total_return_bb', bound_bb=MAX_VALUE_BB,
            architecture='GeLU_LayerNorm_full_range_context_own_hand_action_features',
            training_metadata=self.training_metadata, support_metadata=self.support_metadata,
            calibration=self.calibration,
            arrays_sha256=hashlib.sha256((path / 'arrays.npz').read_bytes()).hexdigest())
        (path / 'metadata.json').write_text(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + '\n')

    @classmethod
    def load(cls, directory):
        path = Path(directory)
        metadata = json.loads((path / 'metadata.json').read_text())
        expected = dict(format='hunl_rebel_belief_v1', feature_version=FEATURE_VERSION,
            hand_order='lexicographic_combinations_range52_choose2', hands=H,
            public_feature_size=PUBLIC_FEATURE_SIZE, hand_feature_size=HAND_FEATURE_SIZE,
            history_slots=HISTORY_SLOTS, value_units='conditional_own_seat_total_return_bb', bound_bb=MAX_VALUE_BB)
        if any(metadata.get(key) != value for key, value in expected.items()):
            raise ValueError("Unsupported ReBeL network/feature contract")
        if hashlib.sha256((path / 'arrays.npz').read_bytes()).hexdigest() != metadata.get('arrays_sha256'):
            raise ValueError("ReBeL network array checksum mismatch")
        with np.load(path / 'arrays.npz', allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
        if any(not np.issubdtype(array.dtype, np.floating) or not np.isfinite(array).all() for array in arrays.values()):
            raise ValueError("ReBeL model arrays must be finite floating-point values")
        result = cls(hidden_size=metadata['hidden_size'], hand_hidden=metadata['hand_hidden'], seed=metadata['seed'])
        result.model.load_state_dict({key: torch.as_tensor(array) for key, array in arrays.items()}, strict=True)
        result.training_metadata = metadata.get('training_metadata', {})
        result.support_metadata = metadata.get('support_metadata', {})
        result.calibration = metadata.get('calibration', {'status': 'unvalidated', 'groups': {}})
        return result


BeliefValuePolicy = ReBeLBeliefModel
