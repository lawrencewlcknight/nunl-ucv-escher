"""Deterministic potential- and policy-aware current-flop abstraction.

Only the public board and each hypothetical player's own hand/policy enter.
No opponent cards, future deal or showdown outcome are features. Labels stay
fixed throughout a local round and both hidden continuation information sets.
These descriptors are draw *patterns*, not clean outs or learned equity.
"""
from __future__ import annotations

import math
import numpy as np

from .flop_rollouts import check
from .modicum import HAND_ARRAY, HANDS
from .strategic_features import rank_cards

ABSTRACTION_REVISION = 1
WINDOWS = (0x100F, *(31 << start for start in range(9)))


def potential_features(board, blueprint, *, deadline=math.inf):
    board = tuple(board)
    if len(board) != 3 or len(set(board)) != 3 or any(c not in range(52) for c in board):
        raise ValueError('A distinct three-card public flop is required')
    check(deadline)
    indices = np.flatnonzero(~np.isin(HAND_ARRAY, board).any(axis=1))
    hands = HAND_ARRAY[indices]
    cards = np.column_stack((hands, np.tile(board, (len(hands), 1))))
    values, categories, _ = rank_cards(cards)
    ordered = np.sort(values)
    strength = (np.searchsorted(ordered, values, 'left') +
                np.searchsorted(ordered, values, 'right')) / (2 * len(values))
    ranks, suits = cards // 4, cards % 4
    hole_ranks, hole_suits = hands // 4, hands % 4
    high, low = hole_ranks.max(axis=1), hole_ranks.min(axis=1)
    bits = np.bitwise_or.reduce(1 << ranks, axis=1)
    # Distinct completion ranks distinguish open-ended/double-gutshot patterns
    # from a single gutshot. Already-made straights have no draw indicator.
    missing = np.zeros(len(hands), dtype=np.int64)
    backdoor = np.zeros(len(hands))
    made_straight = np.zeros(len(hands), dtype=bool)
    for window in WINDOWS:
        matches = sum(((bits & window) & (1 << r)) != 0 for r in range(13))
        missing |= np.where(matches == 4, window & ~bits, 0)
        backdoor += matches == 3
        made_straight |= matches == 5
    straight_draws = sum((missing & (1 << r)) != 0 for r in range(13)) / 4.
    straight_draws[made_straight] = 0.
    flush = np.zeros((len(hands), 5))
    for suit in range(4):
        board_ranks = [c // 4 for c in board if c % 4 == suit]
        total = (suits == suit).sum(axis=1)
        own = hole_suits == suit
        own_high = np.where(own, hole_ranks, -1).max(axis=1)
        available_nut = max(r for r in range(13) if r not in board_ranks)
        quality = np.where(own.any(axis=1), (own_high + 1) / 13., 0.)
        flush[:, 0] = np.maximum(flush[:, 0], (total == 4) * quality)
        flush[:, 1] = np.maximum(flush[:, 1], (total == 3) * quality)
        flush[:, 2] = np.maximum(flush[:, 2], (total >= 3) * (own_high == available_nut))
        flush[:, 3] = np.maximum(flush[:, 3], (len(board_ranks) >= 2) * quality)
        flush[:, 4] = np.maximum(flush[:, 4], (total >= 5) * quality)
    features = np.column_stack((2 * strength, categories / 4., high / 12., low / 12.,
        (high == low).astype(float), (hole_suits[:, 0] == hole_suits[:, 1]).astype(float),
        (hole_ranks > max(c // 4 for c in board)).sum(axis=1) / 2.,
        straight_draws, np.minimum(backdoor, 5) / 5., flush))
    if blueprint is not None:
        if any(int(i) not in blueprint for i in indices):
            raise ValueError('Blueprint must include every board-compatible hypothetical hand')
        actions = sorted({a for i in indices for a in blueprint[int(i)]})
        policy = np.asarray([[blueprint[int(i)].get(a, 0.) for a in actions] for i in indices])
        if not np.isfinite(policy).all() or (policy < 0).any() or (policy.sum(axis=1) <= 0).any():
            raise ValueError('Invalid blueprint rows for abstraction')
        features = np.column_stack((features, .75 * policy / policy.sum(axis=1, keepdims=True)))
    check(deadline)
    return indices, features


def potential_hand_buckets(view, blueprint, buckets=128, *, deadline=math.inf):
    """Fixed-count farthest-first/Lloyd clustering; never depends on hero cards.

    Identical feature rows receive identical labels. Empty clusters are retained
    as unused labels rather than randomly splitting equivalent holdings.
    """
    if type(buckets) is not int or not 1 <= buckets <= 4096:
        raise ValueError('Invalid bucket count')
    indices, features = potential_features(view.board_cards, blueprint, deadline=deadline)
    centers = [features[np.argmax(features[:, 0])].copy()]
    distance = np.sum((features - centers[0]) ** 2, axis=1)
    for _ in range(1, buckets):
        check(deadline)
        next_index = int(np.argmax(distance))
        if distance[next_index] < 1e-14:
            break
        centers.append(features[next_index].copy())
        distance = np.minimum(distance, np.sum((features - centers[-1]) ** 2, axis=1))
    centers = np.asarray(centers)
    norm = (features * features).sum(axis=1)[:, None]
    previous = None
    for _ in range(8):
        check(deadline)
        distances = norm + (centers * centers).sum(axis=1) - 2 * features @ centers.T
        assignment = np.argmin(distances, axis=1)
        if previous is not None and np.array_equal(assignment, previous):
            break
        previous = assignment.copy()
        for bucket in range(len(centers)):
            selected = assignment == bucket
            if selected.any():
                centers[bucket] = features[selected].mean(axis=0)
    labels = np.full(len(HANDS), -1, dtype=np.int16)
    labels[indices] = assignment
    check(deadline)
    return labels
