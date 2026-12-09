"""Learned, information-safe bilateral continuations and bounded leaf payoffs.

Continuation zero is the unchanged blueprint. Other entries are learned
residual policies, not action-bias multipliers. A payoff is an approximation
of *player zero's total terminal return in big blinds*. It is represented as
an inner product so full-range counterfactual values admit exact card-blocker
contractions without materializing a private-hand-pair tensor. Exactness of
that contraction does not imply accuracy of the learned payoff.

New artifacts contain JSON metadata and numeric NPZ arrays; no pickle loader
is used. Both policies and payoff features have explicit information inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .game import DEFAULT_ACTION_MENU, DecisionView, STACK_CHIPS, validate_action_menu
from .modicum import BlueprintOracle, HAND_ARRAY, HANDS
from .strategic_features import rank_cards

HISTORY_SLOTS = 256  # exceeds the pinned engine's 218-event maximum
MAX_VALUE_BB = STACK_CHIPS / 100.0
_CARD_HANDS = np.stack([np.flatnonzero((HAND_ARRAY == card).any(axis=1)) for card in range(52)])
_HAND_ONEHOT = np.zeros((len(HANDS), 52), dtype=np.float32)
_HAND_ONEHOT[np.arange(len(HANDS))[:, None], HAND_ARRAY] = 1
_HAND_ONEHOT.flags.writeable = False
_STRAIGHT_WINDOWS = np.asarray([0x100F, *(31 << start for start in range(9))])
_BIT_COUNTS = np.asarray([n.bit_count() for n in range(8192)], dtype=np.int8)
_HAS_STRAIGHT = ((_STRAIGHT_WINDOWS[None, :] & np.arange(8192)[:, None]) == _STRAIGHT_WINDOWS).any(axis=1)
PAYOFF_FEATURE_VERSION = "own_public_rank_draw_v1"
PAYOFF_STRATEGIC_FEATURES = (
    "hole_high", "hole_low", "pocket_pair", "suited", "gap", "shared_straight_window", "broadway_fraction",
    *(f"made_category_{i}" for i in range(9)), *(f"made_kicker_{i}" for i in range(5)),
    "made_available", "current_win_fraction", "current_tie_fraction", "current_pot_share",
    "max_suit_fraction", "straight_window_fraction", "next_straight_pattern", "next_flush_pattern", "backdoor_flush_pattern",
    "board_paired_fraction", "board_max_multiplicity", "board_max_suit_fraction", "board_straight_window_fraction", "board_high", "board_low",
    "overpair", "matches_board_top", "overcard_fraction", "matches_board_fraction", "flush_blocker_rank", "nut_flush_blocker",
)


def _seat(seat):
    if isinstance(seat, bool) or seat not in (0, 1):
        raise ValueError("seat must be zero or one")
    return int(seat)


def _cards(cards, counts):
    cards = tuple(cards)
    if (len(cards) not in counts or len(set(cards)) != len(cards)
            or any(not isinstance(c, (int, np.integer)) or isinstance(c, bool)
                   or not 0 <= c < 52 for c in cards)):
        raise ValueError("Invalid or duplicate card identifiers")
    return tuple(int(c) for c in cards)


def _history(history):
    result = tuple(float(v) for v in history)
    if len(result) > HISTORY_SLOTS or not all(math.isfinite(x) for x in result):
        raise ValueError("Invalid or oversized public history")
    if any(x not in (-1., -.5, 0.) and not 0 < x <= 1 for x in result):
        raise ValueError("Public history must contain public action codes")
    return result


@dataclass(frozen=True)
class Boundary:
    """Public state just before the next public chance after preflop/flop.

    Private cards and native history deliberately have no fields here. The
    next board card is also absent: continuations are selected before chance.
    """
    board_cards: tuple[int, ...]
    public_history: tuple[float, ...]
    contributions: tuple[int, int]
    street_start: tuple[int, int] = (0, 0)
    action_menu: tuple[str, ...] = DEFAULT_ACTION_MENU

    def __post_init__(self):
        object.__setattr__(self, "board_cards", _cards(self.board_cards, (0, 3)))
        object.__setattr__(self, "public_history", _history(self.public_history))
        for name in ("contributions", "street_start"):
            values = tuple(getattr(self, name))
            if (len(values) != 2 or any(not isinstance(v, (int, np.integer))
                    or isinstance(v, bool) or not 0 <= v <= STACK_CHIPS for v in values)):
                raise ValueError("Boundary amounts must be two valid chip counts")
            object.__setattr__(self, name, tuple(int(v) for v in values))
        if any(x > y for x, y in zip(self.street_start, self.contributions)):
            raise ValueError("Street start cannot exceed total contribution")
        if self.contributions[0] != self.contributions[1]:
            raise ValueError("A completed betting round must have matched contributions")
        object.__setattr__(self, "action_menu", validate_action_menu(self.action_menu))

    @classmethod
    def from_state(cls, state):
        if not state.is_chance_node() or state.is_terminal() or len(state._cards) < 4:
            raise ValueError("Boundary requires public chance after a betting round")
        return cls(tuple(state._cards[4:]), tuple(state._public_history),
                   tuple(state._spent()), tuple(state._street_start),
                   tuple(state.get_game().action_menu))

    @property
    def all_in(self):
        return self.contributions == (STACK_CHIPS, STACK_CHIPS)

    def to_dict(self):
        return {"board_cards": list(self.board_cards),
                "public_history": list(self.public_history),
                "contributions": list(self.contributions),
                "street_start": list(self.street_start),
                "action_menu": list(self.action_menu)}

    @classmethod
    def from_dict(cls, value):
        fields = {"board_cards", "public_history", "contributions", "street_start", "action_menu"}
        if not isinstance(value, dict) or set(value) != fields:
            raise ValueError("Boundary must contain only its declared public fields")
        return cls(**value)


def _public_features(board, history, contributions, street_start):
    cards = np.zeros((3, 52), dtype=np.float32)
    for channel, group in enumerate((board[:3], board[3:4], board[4:5])):
        cards[channel, list(group)] = 1
    events = np.zeros(HISTORY_SLOTS, dtype=np.float32)
    events[:len(history)] = history
    amounts = np.asarray((*contributions, *street_start), dtype=np.float32) / STACK_CHIPS
    return np.concatenate((cards.ravel(), amounts, [len(history) / HISTORY_SLOTS], events)).astype(np.float32)


def _fallback_features(view):
    """Fixed features use public information and the observer's two cards only."""
    own = np.zeros(52, dtype=np.float32)
    own[list(view.hole_cards)] = 1
    start = tuple(a - b for a, b in zip(view.contributions, view.street_contributions))
    public = _public_features(view.board_cards, _history(view.public_history), view.contributions, start)
    amounts = np.asarray((*view.stacks, view.pot, view.to_call,
                          view.min_raise_to or 0, view.max_raise_to or 0), dtype=np.float32) / STACK_CHIPS
    actions = np.asarray([a if a is not None and a >= 2 else 0
                          for a in view.native_actions], dtype=np.float32) / STACK_CHIPS
    return np.concatenate((own, public, np.eye(2)[view.player], np.eye(2)[view.actor],
                           np.eye(4)[view.street], amounts, view.legal_mask, actions)).astype(np.float32)


def _validate_view(view, seat, action_size):
    if not isinstance(view, DecisionView) or view.player != seat or view.actor != seat:
        raise ValueError("Continuation requires the acting seat's DecisionView")
    own = _cards(view.hole_cards, (2,))
    board = _cards(view.board_cards, (0, 3, 4, 5))
    if set(own) & set(board):
        raise ValueError("Own cards overlap the public board")
    if (len(view.legal_mask) != action_size or len(view.native_actions) != action_size
            or any(x not in (0, 1) for x in view.legal_mask) or not any(view.legal_mask)):
        raise ValueError("Invalid legal action mask")


def _fingerprint_blueprint(blueprint):
    model = getattr(blueprint, "model", None)
    if not isinstance(model, nn.Module):
        return None
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        array = value.detach().cpu().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


class _ResidualPolicy(nn.Module):
    def __init__(self, input_size, action_size, hidden_size):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_size, hidden_size), nn.Tanh(),
                                 nn.Linear(hidden_size, action_size))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        return self.net(features)


class Portfolio:
    """A frozen blueprint plus independently learned policies for each seat."""
    def __init__(self, blueprint, *, hidden_size=64, seed=0):
        if int(hidden_size) <= 0:
            raise ValueError("hidden_size must be positive")
        self.blueprint = blueprint
        self.hidden_size, self.seed = int(hidden_size), int(seed)
        self.feature_encoder = getattr(blueprint, "feature_encoder", None)
        self.action_menu = tuple(getattr(self.feature_encoder, "action_menu", DEFAULT_ACTION_MENU))
        self.action_size = len(self.action_menu)
        self.input_size = (int(self.feature_encoder.policy_size) if self.feature_encoder is not None
                           else 52 + 156 + 4 + 1 + HISTORY_SLOTS + 8 + 6 + 2 * self.action_size)
        self.responses = [[], []]
        self.names = [["blueprint"], ["blueprint"]]
        self.metadata = {}
        self._oracle = BlueprintOracle(blueprint, capacity=50000)
        self._optimizers = {}
        model = getattr(blueprint, "model", None)
        if isinstance(model, nn.Module):
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)

    @property
    def sizes(self):
        return tuple(len(entries) + 1 for entries in self.responses)

    def _choice(self, seat, choice):
        seat = _seat(seat)
        if not isinstance(choice, (int, np.integer)) or isinstance(choice, bool) or not 0 <= choice < self.sizes[seat]:
            raise ValueError("Unknown continuation choice")
        return seat, int(choice)

    def add_response(self, seat, *, name=None, seed=None, source_choice=None):
        seat = _seat(seat)
        index = self.sizes[seat]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed + 1009 * seat + index if seed is None else int(seed))
            model = _ResidualPolicy(self.input_size, self.action_size, self.hidden_size)
        if source_choice is not None:
            _, source = self._choice(seat, source_choice)
            if source:
                model.load_state_dict(self.responses[seat][source - 1].state_dict())
        self.responses[seat].append(model.eval())
        self.names[seat].append(str(name) if name is not None else f"response_{index}")
        return index

    def _features(self, views):
        encode = self.feature_encoder.encode_decision if self.feature_encoder is not None else _fallback_features
        features = np.stack([encode(view) for view in views]).astype(np.float32)
        if features.shape != (len(views), self.input_size) or not np.isfinite(features).all():
            raise ValueError("Invalid continuation feature matrix")
        return features

    def _base(self, views):
        # The same frozen weights, legal masks and feature encoder as P368.
        # Batching can change last-bit floating-point results, never the policy.
        # Generic blueprints retain their public DecisionView inference API.
        return self._oracle.many(views)

    def probabilities(self, view, seat, choice):
        return self.many([view], seat, choice)[0]

    def many(self, views, seat, choice):
        seat, choice = self._choice(seat, choice)
        views = list(views)
        for view in views:
            _validate_view(view, seat, self.action_size)
            if tuple(view.action_menu) != self.action_menu:
                raise ValueError("Continuation action menu differs from blueprint")
        if not views:
            return []
        base = self._base(views)
        if choice == 0:
            return base
        features = torch.as_tensor(self._features(views))
        logits, mask = _base_logits(base, views, self.action_size)
        with torch.inference_mode():
            values = torch.softmax((logits + self.responses[seat][choice - 1](features)).masked_fill(~mask, -torch.inf), dim=-1).numpy()
        return [{a: float(row[a]) for a, legal in enumerate(view.legal_mask) if legal}
                for row, view in zip(values, views)]

    def save(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for seat in (0, 1):
            for choice, model in enumerate(self.responses[seat], 1):
                for key, value in model.state_dict().items():
                    arrays[f"s{seat}.c{choice}.{key}"] = value.detach().cpu().numpy()
        np.savez_compressed(path / "arrays.npz", **arrays)
        encoder = self.feature_encoder.metadata() if self.feature_encoder is not None else None
        metadata = dict(format="hunl_learned_portfolio_v1", hidden_size=self.hidden_size,
                        input_size=self.input_size, seed=self.seed, sizes=self.sizes,
                        names=self.names, encoder=encoder, action_menu=self.action_menu,
                        blueprint_sha256=_fingerprint_blueprint(self.blueprint),
                        metadata=self.metadata)
        _write_metadata(path, metadata)

    @classmethod
    def load(cls, directory, blueprint):
        path, metadata, arrays = _read_artifact(directory, "hunl_learned_portfolio_v1")
        result = cls(blueprint, hidden_size=metadata["hidden_size"], seed=metadata["seed"])
        encoder = result.feature_encoder.metadata() if result.feature_encoder is not None else None
        if (metadata["encoder"] != encoder or metadata["input_size"] != result.input_size
                or metadata["action_menu"] != list(result.action_menu)
                or metadata["blueprint_sha256"] != _fingerprint_blueprint(blueprint)):
            raise ValueError("Portfolio blueprint/encoder contract differs")
        expected = set()
        for seat in (0, 1):
            for choice in range(1, metadata["sizes"][seat]):
                result.add_response(seat, name=metadata["names"][seat][choice])
                prefix = f"s{seat}.c{choice}."
                model = result.responses[seat][-1]
                state = {}
                for key in model.state_dict():
                    expected.add(prefix + key)
                    state[key] = torch.as_tensor(arrays[prefix + key])
                model.load_state_dict(state, strict=True)
        if expected != set(arrays):
            raise ValueError("Unexpected portfolio numeric arrays")
        result.metadata = metadata.get("metadata", {})
        return result


def _base_logits(base, views, action_size):
    probabilities = np.zeros((len(views), action_size), dtype=np.float32)
    masks = np.asarray([v.legal_mask for v in views], dtype=bool)
    for index, (distribution, view) in enumerate(zip(base, views)):
        legal = {a for a, valid in enumerate(view.legal_mask) if valid}
        if set(distribution) != legal:
            raise ValueError("Blueprint probabilities must cover exactly the legal actions")
        for action, probability in distribution.items():
            if not math.isfinite(probability) or probability < 0:
                raise ValueError("Invalid blueprint probabilities")
            probabilities[index, action] = probability
        if probabilities[index].sum() <= 0:
            raise ValueError("Blueprint has no probability mass")
    # Small support floor affects learned responses only; choice zero stays exact.
    p = torch.as_tensor(probabilities).clamp_min(1e-8)
    return p.log(), torch.as_tensor(masks)


def train_response(portfolio, seat, choice, views, actions, advantages, *, weights=None,
                   epochs=8, batch_size=256, lr=1e-3, method="policy_gradient",
                   entropy_coefficient=.001, kl_coefficient=.01, temperature=1.,
                   clip_ratio=.2, seed=0, deadline=None):
    """Fit one response to sampled own-seat return advantages.

    ``policy_gradient`` uses centered, normalized advantages with a clipped
    on-policy likelihood ratio against the policy at call entry (set
    ``clip_ratio=None`` for the unclipped REINFORCE objective);
    ``awr`` uses capped exponential advantage weights. Only the chosen residual
    network is optimized. Data collection and mixture/opponent selection belong
    to the caller. An absolute monotonic deadline stops between minibatches.
    """
    seat, choice = portfolio._choice(seat, choice)
    if choice == 0:
        raise ValueError("The blueprint continuation cannot be trained")
    views = list(views)
    if not views:
        raise ValueError("Response training needs samples")
    for view in views:
        _validate_view(view, seat, portfolio.action_size)
    if method not in ("policy_gradient", "awr") or temperature <= 0:
        raise ValueError("Unknown response objective or invalid temperature")
    if clip_ratio is not None and not 0 < clip_ratio < 1:
        raise ValueError("clip_ratio must be in (0, 1) or None")
    if epochs < 1 or batch_size < 1 or lr <= 0 or entropy_coefficient < 0 or kl_coefficient < 0:
        raise ValueError("Invalid response optimization settings")
    actions = np.asarray(actions)
    values = np.asarray(advantages, dtype=np.float64)
    mass = np.ones(len(views)) if weights is None else np.asarray(weights, dtype=np.float64)
    if (actions.shape != (len(views),) or not np.issubdtype(actions.dtype, np.integer)
            or values.shape != actions.shape or mass.shape != actions.shape
            or not np.isfinite(values).all() or not np.isfinite(mass).all()
            or (mass < 0).any() or mass.sum() <= 0):
        raise ValueError("Invalid training actions, advantages or weights")
    if any(a < 0 or a >= portfolio.action_size or not v.legal_mask[a] for a, v in zip(actions, views)):
        raise ValueError("Training action is illegal")
    features = torch.as_tensor(portfolio._features(views))
    base, mask = _base_logits(portfolio._base(views), views, portfolio.action_size)
    base = torch.log_softmax(base.masked_fill(~mask, -torch.inf), dim=-1)
    base_probabilities = base.exp()
    mean = float(np.average(values, weights=mass))
    scale = float(np.sqrt(np.average((values - mean) ** 2, weights=mass)))
    normalized = ((values - mean) / scale if scale > 1e-8 else values / max(1., abs(mean)))
    advantages_t = torch.as_tensor(normalized, dtype=torch.float32)
    weights_t = torch.as_tensor(mass / mass.mean(), dtype=torch.float32)
    actions_t = torch.as_tensor(actions, dtype=torch.long)
    model = portfolio.responses[seat][choice - 1]
    key = (seat, choice)
    if key not in portfolio._optimizers:
        portfolio._optimizers[key] = torch.optim.Adam(model.parameters(), lr=float(lr))
    optimizer = portfolio._optimizers[key]
    for group in optimizer.param_groups:
        group['lr'] = float(lr)
    with torch.no_grad():
        old_logits = (base + model(features)).masked_fill(~mask, -torch.inf)
        old_chosen = torch.log_softmax(old_logits, dim=-1).gather(1, actions_t[:, None]).squeeze(1)
    rng = np.random.default_rng(seed)
    losses, updates, stopped = [], 0, False
    model.train()
    for _ in range(int(epochs)):
        for offset in range(0, len(views), int(batch_size)):
            if deadline is not None and time.monotonic() >= deadline:
                stopped = True
                break
            if offset == 0:
                order = rng.permutation(len(views))
            ids = order[offset:offset + int(batch_size)]
            logits = (base[ids] + model(features[ids])).masked_fill(~mask[ids], -torch.inf)
            logp = torch.log_softmax(logits, dim=-1)
            chosen = logp.gather(1, actions_t[ids, None]).squeeze(1)
            advantage = advantages_t[ids]
            if method == "awr":
                advantage = torch.exp((advantage / temperature).clamp(-5., 5.))
            if method == "policy_gradient" and clip_ratio is not None:
                ratio = torch.exp(chosen - old_chosen[ids])
                objective = torch.minimum(ratio * advantage,
                    ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * advantage)
            else:
                objective = chosen * advantage
            safe_logp = logp.masked_fill(~mask[ids], 0.)
            safe_base = base[ids].masked_fill(~mask[ids], 0.)
            entropy = -(logp.exp() * safe_logp).sum(-1)
            kl = (base_probabilities[ids] * (safe_base - safe_logp)).sum(-1)
            row_loss = -objective - entropy_coefficient * entropy + kl_coefficient * kl
            loss = (row_loss * weights_t[ids]).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            losses.append(float(loss.detach()))
            updates += 1
        if stopped:
            break
    model.eval()
    return dict(loss=float(np.mean(losses)) if losses else None, samples=len(views),
                updates=updates, advantage_mean=mean, advantage_std=scale,
                method=method, stopped_deadline=stopped)


def compatible_contract(own_factors, other_factors, opponent_weights, board_cards=(), *, player=0):
    """Exact blocker-aware contraction of a low-rank approximation.

    Factors have shape H,K,R in global HANDS order. Opponent weights have
    shape H,K and already include opponent reach and continuation strategy.
    Returned H,K values are *unnormalized counterfactual* own-seat bb values;
    there is no division by compatible mass or multiplication by own reach.
    """
    player = _seat(player)
    board = _cards(board_cards, (0, 3, 4, 5))
    own, other = np.asarray(own_factors, dtype=np.float64), np.asarray(other_factors, dtype=np.float64)
    weights = np.asarray(opponent_weights, dtype=np.float64)
    if (own.ndim != 3 or other.ndim != 3 or own.shape[0] != len(HANDS)
            or other.shape[0] != len(HANDS) or own.shape[2] != other.shape[2]
            or own.shape[1] < 1 or other.shape[1] < 1 or own.shape[2] < 1):
        raise ValueError("Expected H,K,R factor arrays in global HANDS order")
    if weights.ndim == 1 and other.shape[1] == 1:
        weights = weights[:, None]
    if (weights.shape != other.shape[:2] or not np.isfinite(weights).all()
            or (weights < 0).any() or not np.isfinite(own).all() or not np.isfinite(other).all()):
        raise ValueError("Invalid factors or opponent weights")
    valid = ~np.isin(HAND_ARRAY, board).any(axis=1)
    weighted = np.einsum("hkr,hk->hr", other, weights, optimize=True) * valid[:, None]
    # Each card belongs to exactly 51 global holdings. Gather/reduce avoids
    # the much slower repeated-index np.add.at scatter in every CFR sweep.
    by_card = weighted[_CARD_HANDS].sum(axis=1)
    # The identical holding occurs in both excluded card sets, hence +weighted.
    compatible = weighted.sum(axis=0) - by_card[HAND_ARRAY[:, 0]] - by_card[HAND_ARRAY[:, 1]] + weighted
    values = np.einsum("hkr,hr->hk", own, compatible, optimize=True) * valid[:, None]
    return values if player == 0 else -values


@dataclass(frozen=True)
class PayoffRow:
    boundary: Boundary
    h0: int
    h1: int
    c0: int
    c1: int
    value_bb: float


def _row(row, choices):
    if isinstance(row, dict):
        row = PayoffRow(**row)
    if not isinstance(row, PayoffRow):
        raise ValueError("Expected PayoffRow or its dictionary fields")
    boundary = Boundary.from_dict(row.boundary) if isinstance(row.boundary, dict) else row.boundary
    if not isinstance(boundary, Boundary):
        raise ValueError("Payoff row needs a public Boundary")
    for h in (row.h0, row.h1):
        if not isinstance(h, (int, np.integer)) or isinstance(h, bool) or not 0 <= h < len(HANDS):
            raise ValueError("Invalid global hand index")
    cards = (*HANDS[row.h0], *HANDS[row.h1], *boundary.board_cards)
    if len(set(cards)) != len(cards):
        raise ValueError("Payoff training deal violates card blockers")
    for c, count in zip((row.c0, row.c1), choices):
        if not isinstance(c, (int, np.integer)) or isinstance(c, bool) or not 0 <= c < count:
            raise ValueError("Invalid continuation choice")
    if not math.isfinite(row.value_bb) or abs(row.value_bb) > MAX_VALUE_BB + 1e-6:
        raise ValueError("Payoff value must be finite total-return bb within stack bounds")
    return PayoffRow(boundary, int(row.h0), int(row.h1), int(row.c0), int(row.c1), float(row.value_bb))


class _FactorNet(nn.Module):
    def __init__(self, input_size, choices, rank, hidden_size):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(input_size, hidden_size), nn.Tanh(),
                                   nn.Linear(hidden_size, hidden_size), nn.Tanh())
        self.head = nn.Linear(hidden_size, choices * rank)
        self.choices, self.rank = choices, rank

    def forward(self, features):
        return torch.tanh(self.head(self.trunk(features))).reshape(-1, self.choices, self.rank) * math.sqrt(MAX_VALUE_BB / self.rank)


@lru_cache(maxsize=64)
def _strategic_hand_features(board):
    """Vectorized own/public descriptors, shared across public betting patterns.

    Flop strength compares current five-card ranks with uniform compatible
    opponents. Draw entries describe patterns, not guaranteed winning outs.
    No observed opponent hand or sampled future card is an input.
    """
    board = _cards(board, (0, 3))
    result = np.zeros((len(HANDS), len(PAYOFF_STRATEGIC_FEATURES)), dtype=np.float32)
    hr = HAND_ARRAY // 4 + 2
    hole_mask = (1 << (hr[:, 0] - 2)) | (1 << (hr[:, 1] - 2))
    pairs = hr[:, 0] == hr[:, 1]
    shared = ((hole_mask[:, None] & _STRAIGHT_WINDOWS) == hole_mask[:, None]).any(axis=1) & ~pairs
    result[:, :7] = np.column_stack((hr.max(axis=1) / 14., hr.min(axis=1) / 14., pairs,
        HAND_ARRAY[:, 0] % 4 == HAND_ARRAY[:, 1] % 4, np.abs(hr[:, 0] - hr[:, 1]) / 12.,
        shared, (hr >= 10).mean(axis=1)))
    if board:
        valid = ~np.isin(HAND_ARRAY, board).any(axis=1)
        ids = np.flatnonzero(valid)
        hands = HAND_ARRAY[ids]
        visible = np.column_stack((hands, np.broadcast_to(board, (len(ids), 3))))
        ranks, categories, kickers = rank_cards(visible)
        result[ids, 7 + categories] = 1
        result[ids, 16:21] = kickers / 14.
        result[ids, 21] = 1
        _, groups = np.unique(ranks, return_inverse=True)
        count = int(groups.max()) + 1
        counts = np.bincount(groups, minlength=count)
        card_counts = np.bincount(np.concatenate((hands[:, 0] * count + groups,
            hands[:, 1] * count + groups)), minlength=52 * count).reshape(52, count)
        prefix = np.concatenate(([0], np.cumsum(counts)))
        card_prefix = np.column_stack((np.zeros(52), np.cumsum(card_counts, axis=1)))
        a, b = hands.T
        wins = prefix[groups] - card_prefix[a, groups] - card_prefix[b, groups]
        ties = counts[groups] - card_counts[a, groups] - card_counts[b, groups] + 1
        compatible = math.comb(52 - len(board) - 2, 2)
        result[ids, 22:25] = np.column_stack((wins, ties, wins + .5 * ties)) / compatible

        rank_counts = np.eye(13, dtype=np.int8)[visible // 4].sum(axis=1)
        suit_counts = np.eye(4, dtype=np.int8)[visible % 4].sum(axis=1)
        masks = ((rank_counts > 0) * (1 << np.arange(13))).sum(axis=1)
        max_suit = suit_counts.max(axis=1)
        windows = _BIT_COUNTS[masks[:, None] & _STRAIGHT_WINDOWS].max(axis=1)
        possible_straight = _HAS_STRAIGHT[masks[:, None] | (1 << np.arange(13))]
        straight_outs = ((4 - rank_counts) * possible_straight).sum(axis=1) * ~_HAS_STRAIGHT[masks]
        flush_outs = ((13 - suit_counts) * (suit_counts == 4)).sum(axis=1) * (max_suit < 5)
        backdoor_flush = ((suit_counts == 3).sum(axis=1) * math.comb(10, 2)
                          / math.comb(47, 2)) * (max_suit == 3)
        result[ids, 25:30] = np.column_stack((max_suit / 5., windows / 5.,
            straight_outs / 47., flush_outs / 47., backdoor_flush))

        br = np.asarray(board) // 4 + 2
        board_rank_counts = np.bincount(br - 2, minlength=13)
        board_suit_counts = np.bincount(np.asarray(board) % 4, minlength=4)
        board_mask = sum(1 << (int(r) - 2) for r in set(br))
        result[ids, 30:36] = ((board_rank_counts >= 2).sum() / 2.,
            board_rank_counts.max() / 4., board_suit_counts.max() / 5.,
            _BIT_COUNTS[board_mask & _STRAIGHT_WINDOWS].max() / 5., br.max() / 14., br.min() / 14.)
        dominant = int(board_suit_counts.argmax())
        suited_ranks = np.where(hands % 4 == dominant, hands // 4 + 2, 0).max(axis=1)
        available_high = max(c // 4 + 2 for c in range(dominant, 52, 4) if c not in board)
        flush_relevant = board_suit_counts[dominant] >= 2
        result[ids, 36:42] = np.column_stack((pairs[ids] & (hr[ids, 0] > br.max()),
            (hr[ids] == br.max()).any(axis=1), (hr[ids] > br.max()).mean(axis=1),
            np.isin(hr[ids], br).mean(axis=1), suited_ranks / 14. * flush_relevant,
            (suited_ranks == available_high) & flush_relevant))
        result[~valid] = 0
    result.flags.writeable = False
    return result


def _payoff_features(boundary, hands):
    indices = np.asarray(hands)
    own = _HAND_ONEHOT[indices]
    public = _public_features(boundary.board_cards, boundary.public_history,
                              boundary.contributions, boundary.street_start)
    strategic = _strategic_hand_features(boundary.board_cards)[indices]
    return np.concatenate((own, strategic, np.broadcast_to(public, (len(hands), len(public)))), axis=1)


class LowRankPayoff:
    """Public-conditioned factor heads with a hard +/-200 bb value bound.

    Both hypothetical hands may appear in supervised rollout rows. Inference
    takes only a public Boundary and enumerates *all* hands, without receiving
    the observed private deal. Calibration is held-out evidence, never a claim
    that the model's residuals are guaranteed utility bounds.
    """
    def __init__(self, choices=(1, 1), *, rank=16, hidden_size=64, seed=0):
        choices = tuple(choices)
        if (len(choices) != 2 or any(not isinstance(k, (int, np.integer)) or k < 1 for k in choices)
                or int(rank) < 1 or int(hidden_size) < 1):
            raise ValueError("Positive seat choice counts, rank and width are required")
        self.choices = tuple(int(k) for k in choices)
        self.rank, self.hidden_size, self.seed = int(rank), int(hidden_size), int(seed)
        self.input_size = 52 + len(PAYOFF_STRATEGIC_FEATURES) + 156 + 4 + 1 + HISTORY_SLOTS
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.models = nn.ModuleList([_FactorNet(self.input_size, k, self.rank, self.hidden_size)
                                         for k in self.choices])
        self.models.eval()
        self.calibration = {"status": "unvalidated", "samples": 0}
        self.metadata = {}

    def resize_choices(self, choices, *, seed=None):
        choices = tuple(int(k) for k in choices)
        if len(choices) != 2 or any(new < old for new, old in zip(choices, self.choices)):
            raise ValueError("Choice counts may only expand")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed if seed is None else int(seed))
            for seat, count in enumerate(choices):
                if count == self.choices[seat]:
                    continue
                model = self.models[seat]
                head = nn.Linear(self.hidden_size, count * self.rank)
                with torch.no_grad():
                    size = self.choices[seat] * self.rank
                    head.weight[:size].copy_(model.head.weight)
                    head.bias[:size].copy_(model.head.bias)
                model.head, model.choices = head, count
        self.choices = choices
        self.models.eval()
        self.calibration = {"status": "unvalidated", "samples": 0}
        return self

    def factors(self, boundary):
        if isinstance(boundary, dict):
            boundary = Boundary.from_dict(boundary)
        if not isinstance(boundary, Boundary):
            raise ValueError("Payoff inference requires a public Boundary")
        features = torch.as_tensor(_payoff_features(boundary, np.arange(len(HANDS))))
        valid = ~np.isin(HAND_ARRAY, boundary.board_cards).any(axis=1)
        with torch.inference_mode():
            factors = [model(features).numpy().astype(np.float64) for model in self.models]
        for seat, factor in enumerate(factors):
            if boundary.all_in:
                factor[:] = factor[:, :1, :]
            factor[~valid] = 0
        return tuple(factors)

    def _tensors(self, rows):
        arrays = [np.empty((len(rows), self.input_size), dtype=np.float32) for _ in (0, 1)]
        by_boundary = defaultdict(list)
        for index, row in enumerate(rows):
            by_boundary[row.boundary].append(index)
        for boundary, indices in by_boundary.items():
            for seat in (0, 1):
                hands = [rows[i].h0 if seat == 0 else rows[i].h1 for i in indices]
                arrays[seat][indices] = _payoff_features(boundary, hands)
        features = [torch.as_tensor(array) for array in arrays]
        choices = torch.tensor([[0 if row.boundary.all_in else row.c0,
                                  0 if row.boundary.all_in else row.c1] for row in rows], dtype=torch.long)
        target = torch.tensor([row.value_bb for row in rows], dtype=torch.float32)
        return features, choices, target

    def _predict_batches(self, features, choices, batch_size=4096):
        result = np.empty(len(choices), dtype=np.float64)
        with torch.inference_mode():
            for offset in range(0, len(choices), batch_size):
                selection = slice(offset, offset + batch_size)
                result[selection] = self._predict([f[selection] for f in features], choices[selection]).numpy()
        return result

    def _predict(self, features, choices):
        rows = torch.arange(len(choices))
        f0 = self.models[0](features[0])[rows, choices[:, 0]]
        f1 = self.models[1](features[1])[rows, choices[:, 1]]
        return (f0 * f1).sum(-1)

    def predict_rows(self, rows):
        rows = [_row(row, self.choices) for row in rows]
        if not rows:
            return np.empty(0, dtype=np.float64)
        features, choices, _ = self._tensors(rows)
        return self._predict_batches(features, choices)

    def fit(self, rows, *, epochs=20, batch_size=256, lr=1e-3, seed=0, deadline=None):
        rows = [_row(row, self.choices) for row in rows]
        if not rows or epochs < 1 or batch_size < 1 or lr <= 0:
            raise ValueError("Payoff fitting requires rows and positive optimization settings")
        if deadline is not None and time.monotonic() >= deadline:
            return dict(loss=None, samples=len(rows), updates=0, train_rmse_bb=None, stopped_deadline=True)
        features, choices, target = self._tensors(rows)
        optimizer = torch.optim.Adam(self.models.parameters(), lr=float(lr))
        rng = np.random.default_rng(seed)
        losses, updates, stopped = [], 0, False
        self.models.train()
        for _ in range(int(epochs)):
            order = rng.permutation(len(rows))
            for offset in range(0, len(rows), int(batch_size)):
                if deadline is not None and time.monotonic() >= deadline:
                    stopped = True
                    break
                ids = order[offset:offset + int(batch_size)]
                prediction = self._predict([f[ids] for f in features], choices[ids])
                loss = ((prediction - target[ids]) / MAX_VALUE_BB).square().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.models.parameters(), 5.)
                optimizer.step()
                losses.append(float(loss.detach()))
                updates += 1
            if stopped:
                break
        self.models.eval()
        self.calibration = {"status": "unvalidated", "samples": 0}
        residual = None if stopped else self._predict_batches(features, choices) - target.numpy()
        return dict(loss=float(np.mean(losses)) if losses else None, samples=len(rows), updates=updates,
                    train_rmse_bb=None if residual is None else float(np.sqrt(np.mean(residual ** 2))), stopped_deadline=stopped)

    def calibrate(self, heldout_rows, *, quantile=.95):
        """Record empirical held-out error; caller is responsible for independence."""
        rows = [_row(row, self.choices) for row in heldout_rows]
        if not rows or not 0 < quantile < 1:
            raise ValueError("Calibration requires held-out rows and a valid quantile")
        residual = self.predict_rows(rows) - np.asarray([r.value_bb for r in rows])
        self.calibration = dict(status="empirical_heldout", samples=len(rows),
            rmse_bb=float(np.sqrt(np.mean(residual ** 2))), bias_bb=float(residual.mean()),
            mae_bb=float(np.abs(residual).mean()), quantile=float(quantile),
            absolute_error_quantile_bb=float(np.quantile(np.abs(residual), quantile)),
            max_absolute_error_bb=float(np.abs(residual).max()))
        return dict(self.calibration)

    def save(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        arrays = {key: value.detach().cpu().numpy() for key, value in self.models.state_dict().items()}
        np.savez_compressed(path / "arrays.npz", **arrays)
        _write_metadata(path, dict(format="hunl_low_rank_payoff_v1", choices=self.choices,
            rank=self.rank, hidden_size=self.hidden_size, seed=self.seed, history_slots=HISTORY_SLOTS,
            feature_version=PAYOFF_FEATURE_VERSION, strategic_features=PAYOFF_STRATEGIC_FEATURES,
            value_units="player0_total_return_bb", bound_bb=MAX_VALUE_BB,
            calibration=self.calibration, metadata=self.metadata))

    @classmethod
    def load(cls, directory):
        _, metadata, arrays = _read_artifact(directory, "hunl_low_rank_payoff_v1")
        if (metadata["history_slots"] != HISTORY_SLOTS or metadata["bound_bb"] != MAX_VALUE_BB
                or metadata.get("feature_version") != PAYOFF_FEATURE_VERSION
                or metadata.get("strategic_features") != list(PAYOFF_STRATEGIC_FEATURES)
                or metadata["value_units"] != "player0_total_return_bb"):
            raise ValueError("Unsupported payoff feature or utility contract")
        result = cls(metadata["choices"], rank=metadata["rank"], hidden_size=metadata["hidden_size"], seed=metadata["seed"])
        result.models.load_state_dict({key: torch.as_tensor(value) for key, value in arrays.items()}, strict=True)
        result.calibration = metadata["calibration"]
        result.metadata = metadata.get("metadata", {})
        return result


def _write_metadata(path, metadata):
    metadata = {**metadata, "arrays_sha256": hashlib.sha256((path / "arrays.npz").read_bytes()).hexdigest()}
    (path / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _read_artifact(directory, expected_format):
    path = Path(directory)
    metadata = json.loads((path / "metadata.json").read_text())
    if metadata.get("format") != expected_format:
        raise ValueError("Unsupported learned artifact format")
    if hashlib.sha256((path / "arrays.npz").read_bytes()).hexdigest() != metadata.get("arrays_sha256"):
        raise ValueError("Learned artifact array checksum differs")
    with np.load(path / "arrays.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    if any(not np.issubdtype(value.dtype, np.number) or not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("Learned artifact arrays must be finite numeric values")
    return path, metadata, arrays
