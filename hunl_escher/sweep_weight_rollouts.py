"""Held-out, paired root-action values for the sweep/weight diagnostic.

Only the public root and factored ranges determine sampled deals. Each legal
root action is forced, then both players use unchanged full-menu P368. Common
cards and keyed continuation uniforms pair the action alternatives. Root action
selection is integrated later, so no extra policy-sampling noise is introduced.
These are conditional turn-position values, not whole-agent match results.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import time

import numpy as np

from .modicum import HANDS, HAND_ARRAY, rebuild_public
from .search_cfr import SearchBudgetExpired


class SweepWeightRolloutExpired(TimeoutError):
    """The entire paired action panel was not completed within its deadline."""


@dataclass(frozen=True)
class RootActionValues:
    hand_indices: np.ndarray
    actions: tuple[int, ...]
    values_bb: np.ndarray
    metadata: dict


def _check(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise SweepWeightRolloutExpired("Held-out root-action evaluation deadline elapsed")


def _validated_reach(view, reach):
    reach = np.asarray(reach, dtype=np.float64).copy()
    if reach.shape != (2, len(HANDS)) or not np.isfinite(reach).all() or (reach < 0).any():
        raise ValueError("Expected finite nonnegative ranges with shape (2, 1326)")
    blocked = np.isin(HAND_ARRAY, tuple(view.board_cards)).any(axis=1)
    if np.any(reach[:, blocked] > 0):
        raise ValueError("Ranges must already exclude public-board conflicts")
    mass = reach.sum(axis=1)
    if (mass <= 0).any() or not np.isfinite(mass).all():
        raise ValueError("Each private-hand range needs positive mass")
    reach /= mass[:, None]
    by_card = np.bincount(HAND_ARRAY.ravel(), weights=np.repeat(reach[1], 2), minlength=52)
    compatible = (reach[1].sum() - by_card[HAND_ARRAY[:, 0]]
                  - by_card[HAND_ARRAY[:, 1]] + reach[1])
    marginal = reach[0] * np.maximum(compatible, 0.)
    mass = float(marginal.sum())
    if mass <= 0:
        raise ValueError("Ranges have no compatible private-hand deals")
    marginal /= mass
    cdf = np.cumsum(marginal)
    cdf[-1] = 1.
    return reach, cdf


def _draw_deal(reach, first_cdf, rng, board):
    """Exact joint draw proportional to r0(h0) r1(h1) with card blockers."""
    first = min(int(np.searchsorted(first_cdf, rng.random(), side="right")), len(HANDS) - 1)
    mask = ~np.isin(HAND_ARRAY, HAND_ARRAY[first]).any(axis=1)
    conditional = reach[1] * mask
    mass = float(conditional.sum())
    if mass <= 0:
        raise ValueError("Sampled private hand has no compatible opponent holding")
    cdf = np.cumsum(conditional)
    second = min(int(np.searchsorted(cdf, rng.random() * mass, side="right")), len(HANDS) - 1)
    used = set((*HANDS[first], *HANDS[second], *board))
    deck = np.asarray([card for card in range(52) if card not in used], dtype=np.int16)
    rng.shuffle(deck)
    return (first, second), tuple(int(card) for card in deck)


def _continuation_uniform(seed, sample, view, root_history_length):
    # Omit the forced root action so corresponding continuation histories use
    # the same draw across root alternatives. Distinct future public histories
    # receive independent deterministic draws; no hidden cards enter the key.
    key = (seed, sample, view.actor, view.street,
           tuple(view.public_history[root_history_length + 1:]))
    digest = hashlib.blake2b(repr(key).encode("ascii"), digest_size=8,
                             person=b"sw-weight-crn").digest()
    return (int.from_bytes(digest, "big") >> 11) / 2**53


def _draw_action(view, row, uniform):
    legal = tuple(action for action, flag in enumerate(view.legal_mask) if flag)
    if any(action not in legal for action, probability in row.items() if probability != 0):
        raise ValueError("Continuation oracle assigned probability to an illegal action")
    probabilities = np.asarray([row.get(action, 0.) for action in legal], dtype=np.float64)
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("Invalid continuation action probabilities")
    mass = float(probabilities.sum())
    if mass <= 0:
        raise ValueError("Continuation has no legal probability mass")
    cdf = np.cumsum(probabilities / mass)
    cdf[-1] = 1.
    return legal[min(int(np.searchsorted(cdf, uniform, side="right")), len(legal) - 1)]


def evaluate_root_actions(game, view, reach, oracle, *, samples=4096, seed=20261218,
                          deadline=None, batch_size=64):
    """Return one complete paired payoff panel, in root-actor net big blinds.

    ``oracle.many(views)`` must expose only each acting player's information.
    Sampled opposing cards are used by the simulator, never passed in a player's
    decision view. Original ``view.hole_cards`` is deliberately ignored. Every
    root action includes min-raise/double-pot whenever legal; neither the root
    nor continuation is projected onto the solver's narrower action menu.
    """
    if type(samples) is not int or samples < 1:
        raise ValueError("samples must be a positive integer")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError("deadline must be finite or None")
    if view.street != 2 or len(view.board_cards) != 4 or view.actor not in (0, 1):
        raise ValueError("A public turn decision root is required")
    actions = tuple(action for action, flag in enumerate(view.legal_mask) if flag)
    if len(actions) < 2:
        raise ValueError("Root requires at least two legal actions")
    started = time.monotonic()
    _check(deadline)
    reach, first_cdf = _validated_reach(view, reach)
    indices = np.empty(samples, dtype=np.int32)
    values = np.full((samples, len(actions)), np.nan, dtype=np.float64)
    draw_hash = hashlib.sha256()
    root_history_length, board_count = len(view.public_history), len(view.board_cards)
    decisions = batches = completed_trajectories = 0
    max_steps = game.max_game_length() + 16
    for offset in range(0, samples, batch_size):
        _check(deadline)
        pending = []
        for sample in range(offset, min(samples, offset + batch_size)):
            _check(deadline)
            rng = np.random.default_rng(np.random.SeedSequence([seed, sample, 2026121801]))
            hands, deck = _draw_deal(reach, first_cdf, rng, view.board_cards)
            indices[sample] = hands[view.actor]
            draw_hash.update(np.asarray((*hands, *deck), dtype="<i2").tobytes())
            root = rebuild_public(game, view.public_history, view.board_cards,
                                  (HANDS[hands[0]], HANDS[hands[1]]))
            observed = root.decision_view()
            if (root.is_terminal() or root.is_chance_node()
                    or observed.actor != view.actor or observed.legal_mask != view.legal_mask
                    or observed.native_actions != view.native_actions):
                raise ValueError("Public root reconstruction disagrees with the supplied view")
            for column, action in enumerate(actions):
                state = root.clone()
                state.apply_action(action)
                pending.append((sample, column, state, deck, 0))
        while pending:
            _check(deadline)
            decisions_now, views, next_pending = [], [], []
            for sample, column, state, deck, steps in pending:
                _check(deadline)
                while not state.is_terminal() and state.is_chance_node():
                    if steps >= max_steps:
                        raise ValueError("Continuation exceeded the engine hand-length bound")
                    card_offset = len(state._cards) - 4 - board_count
                    if card_offset < 0 or card_offset >= len(deck):
                        raise ValueError("Continuation requested an invalid public-card offset")
                    state.apply_native_action(deck[card_offset])
                    steps += 1
                if state.is_terminal():
                    values[sample, column] = float(state.returns()[view.actor]) / 100.
                    completed_trajectories += 1
                    continue
                if steps >= max_steps:
                    raise ValueError("Continuation exceeded the engine hand-length bound")
                decision = state.decision_view()
                views.append(decision)
                decisions_now.append((sample, column, state, deck, steps, decision))
            if not views:
                break
            try:
                rows = oracle.many(views)
            except SearchBudgetExpired as exc:
                raise SweepWeightRolloutExpired("Continuation inference deadline elapsed") from exc
            _check(deadline)
            if len(rows) != len(views):
                raise ValueError("Continuation oracle returned the wrong number of policies")
            batches += 1
            decisions += len(views)
            for record, row in zip(decisions_now, rows, strict=True):
                sample, column, state, deck, steps, decision = record
                uniform = _continuation_uniform(seed, sample, decision, root_history_length)
                state.apply_action(_draw_action(decision, row, uniform))
                next_pending.append((sample, column, state, deck, steps + 1))
            pending = next_pending
    _check(deadline)
    if not np.isfinite(values).all() or completed_trajectories != samples * len(actions):
        raise ValueError("Incomplete or nonfinite held-out root-action panel")
    indices.flags.writeable = False
    values.flags.writeable = False
    metadata = dict(status="COMPLETE", samples=samples, actions=list(actions),
                    root_actor=view.actor, trajectories=completed_trajectories,
                    decisions=decisions, inference_batches=batches,
                    elapsed_seconds=time.monotonic() - started, seed=seed,
                    draw_sha256=draw_hash.hexdigest(),
                    payoff_units="root-actor net bb conditional on this turn position",
                    root_actions="all legal full-menu actions",
                    continuation="unchanged full-menu P368 for both seats",
                    distribution="exact blocker-aware factored root joint",
                    randomness="paired private holdings and deck; public-history-keyed continuation uniforms",
                    original_private_cards_used=False)
    return RootActionValues(indices, actions, values, metadata)


def score_root_rows(panel, rows):
    """Rao-Blackwellize root action selection, preserving paired sample values."""
    rows = np.asarray(rows, dtype=np.float64)
    if rows.shape != (len(HANDS), len(panel.actions)):
        raise ValueError("Expected one full-menu root policy row per private holding")
    selected = rows[panel.hand_indices]
    if (not np.isfinite(selected).all() or (selected < 0).any()
            or not np.allclose(selected.sum(axis=1), 1., atol=1e-10, rtol=1e-10)):
        raise ValueError("Sampled root policies must be normalized finite distributions")
    return np.einsum("ij,ij->i", selected, panel.values_bb)
