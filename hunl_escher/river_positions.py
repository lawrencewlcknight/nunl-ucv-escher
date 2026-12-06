"""Frozen public river games with exact blueprint-history Bayesian ranges.

The exact range is the posterior under *blueprint self-play*.  ``card_only_joint``
is a deliberately misspecified ablation that ignores the betting history; it is
not a reconstruction of the depth-limited search wrapper's belief errors.
Neither root construction nor terminal valuation uses the sampled live holes.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
import random
import time

import numpy as np

from .game import STACK_CHIPS, load_hunl_game
from .modicum import BlueprintOracle, draw, native_from_code, rebuild_public
from .river_solver import RiverGame, RiverNode
from .search_cfr import SearchBudgetExpired
from .strategic_features import rank_cards


RESTRICTED_ACTIONS = frozenset(("fold", "check_call", "half_pot", "pot", "all_in"))


class PositionBuildError(ValueError):
    """A position cannot be represented by the requested exact bounded game."""


class PositionBudgetExpired(TimeoutError):
    """The absolute construction deadline elapsed."""


@dataclass(frozen=True)
class RiverPosition:
    game: RiverGame
    card_only_joint: np.ndarray
    hands: tuple[tuple[int, int], ...]
    metadata: dict


def _check_deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise PositionBudgetExpired("River position construction deadline elapsed")


def _restricted_actions(view, raises, max_raises):
    return tuple(a for a, legal in enumerate(view.legal_mask)
                 if legal and view.action_menu[a] in RESTRICTED_ACTIONS
                 and (raises < max_raises or view.native_actions[a] in (0, 1)))


def _rows(oracle, view, hands):
    try:
        return oracle.many([replace(view, hole_cards=hand) for hand in hands])
    except SearchBudgetExpired as exc:
        raise PositionBudgetExpired("River blueprint inference deadline elapsed") from exc


def _freeze(array):
    array.flags.writeable = False
    return array


def _history_reach(game, view, hands, oracle, deadline):
    """Bayes factors for each actor's actions in the original, unrestricted game."""
    available = tuple(card for card in range(52) if card not in view.board_cards)
    dummy = available[:4]
    replay = game.new_initial_state()
    reach = np.ones((2, len(hands)), dtype=np.float64)
    cursor = observed_actions = 0
    for code in view.public_history:
        _check_deadline(deadline)
        if code == 0:
            card = dummy[cursor] if cursor < 4 else view.board_cards[cursor - 4]
            replay.apply_native_action(int(card))
            cursor += 1
            continue
        acting_view = replay.decision_view()
        native = native_from_code(code)
        try:
            action = acting_view.native_actions.index(native)
        except ValueError as exc:
            raise PositionBuildError("History contains an action outside the blueprint menu") from exc
        rows = _rows(oracle, acting_view, hands)
        actor = acting_view.actor
        reach[actor] *= np.asarray([row.get(action, 0.) for row in rows])
        mass = reach[actor].sum()
        if not np.isfinite(mass) or mass <= 0:
            raise PositionBuildError("Public history has zero blueprint probability")
        # Scaling a factor does not change the final joint and avoids underflow.
        reach[actor] /= mass
        replay.apply_native_action(native)
        observed_actions += 1
    return reach, observed_actions


def build_position(state, blueprint, *, max_raises=2, max_nodes=256,
                   deadline=None, hands=None):
    """Build an exact terminal river game from a blueprint self-play public root.

    ``hands`` is an optional restricted test domain. Production callers omit it,
    retaining all C(47, 2)=1,081 holdings for each player. The tree restricts new
    river actions, but history likelihoods always use the full original menu.
    Node/deadline bounds fail explicitly; they never substitute leaf estimates.
    """
    if type(max_raises) is not int or max_raises < 0:
        raise PositionBuildError("max_raises must be a nonnegative integer")
    if type(max_nodes) is not int or max_nodes < 1:
        raise PositionBuildError("max_nodes must be a positive integer")
    _check_deadline(deadline)
    if state.is_terminal() or state.is_chance_node():
        raise PositionBuildError("A nonterminal river decision is required")
    view = state.decision_view()
    if view.street != 3 or len(view.board_cards) != 5:
        raise PositionBuildError("A complete five-card river board is required")
    if min(view.stacks) <= 0 or view.min_raise_to is None:
        raise PositionBuildError("Both players must have active stacks at the root")
    root_actions = _restricted_actions(view, 0, max_raises)
    if len(root_actions) < 2:
        raise PositionBuildError("The restricted root must offer at least two actions")
    board = tuple(view.board_cards)
    available = tuple(card for card in range(52) if card not in board)
    if hands is None:
        holdings = tuple(combinations(available, 2))
    else:
        holdings = tuple(tuple(sorted(hand)) for hand in hands)
        if (not holdings or len(set(holdings)) != len(holdings)
                or any(len(hand) != 2 or len(set(hand)) != 2
                       or any(type(card) is not int or card not in available for card in hand)
                       for hand in holdings)):
            raise PositionBuildError("hands must be unique, valid, board-compatible pairs")
    cards = np.asarray(holdings, dtype=np.int16)
    compatible = ~(cards[:, None, 0] == cards[None, :, 0])
    compatible &= cards[:, None, 0] != cards[None, :, 1]
    compatible &= cards[:, None, 1] != cards[None, :, 0]
    compatible &= cards[:, None, 1] != cards[None, :, 1]
    if not compatible.any():
        raise PositionBuildError("No compatible private-hand pairs")
    card_only = compatible.astype(np.float64)
    card_only /= card_only.sum()
    oracle = BlueprintOracle(blueprint, capacity=50000)
    oracle.deadline = deadline
    game = state.get_game()
    reach, observed_actions = _history_reach(game, view, holdings, oracle, deadline)
    joint = reach[0, :, None] * reach[1, None, :] * compatible
    mass = joint.sum()
    if not np.isfinite(mass) or mass <= 0:
        raise PositionBuildError("No compatible deals have positive blueprint-history probability")
    joint /= mass
    # Native transitions use independent dummy cards. Only public state survives.
    public = rebuild_public(game, view.public_history, board,
                            (available[:2], available[2:4]))
    ranks = rank_cards(np.column_stack((cards, np.tile(board, (len(cards), 1)))))[0]
    comparison = np.sign(ranks[:, None] - ranks[None, :])
    payoff_cache = {}
    node_count = terminal_count = 0

    def build(current, raises, folder=None):
        nonlocal node_count, terminal_count
        _check_deadline(deadline)
        node_count += 1
        if node_count > max_nodes:
            raise PositionBuildError(f"Exact river tree exceeds max_nodes={max_nodes}")
        key = repr((board, current._public_history))
        if current.is_terminal():
            terminal_count += 1
            spent = current._spent()
            payoff_key = folder, spent
            if payoff_key not in payoff_cache:
                if folder is not None:
                    value = -spent[0] / 100 if folder == 0 else spent[1] / 100
                    payoff = np.full((len(holdings), len(holdings)), value)
                else:
                    payoff = np.where(comparison > 0, spent[1] / 100,
                                      np.where(comparison < 0, -spent[0] / 100,
                                               (spent[1] - spent[0]) / 200))
                payoff_cache[payoff_key] = _freeze(payoff)
            return RiverNode(player=-1, children={}, payoff=payoff_cache[payoff_key], key=key)
        if current.is_chance_node():
            raise PositionBuildError("A river tree unexpectedly reached chance")
        decision = current.decision_view()
        actions = _restricted_actions(decision, raises, max_raises)
        if not actions:
            raise PositionBuildError("A river decision has no restricted legal actions")
        rows = _rows(oracle, decision, holdings)
        policy = np.asarray([[row.get(a, 0.) for a in actions] for row in rows], dtype=np.float64)
        masses = policy.sum(axis=1)
        if not np.isfinite(policy).all() or (masses <= 0).any():
            raise PositionBuildError("Blueprint has zero probability on a restricted action menu")
        policy /= masses[:, None]
        children = {}
        for action in actions:
            native = decision.native_actions[action]
            children[action] = build(current.child(action), raises + (native >= 2),
                                     decision.actor if native == 0 else None)
        return RiverNode(player=decision.actor, children=children,
                         blueprint=_freeze(policy), key=key)

    root = build(public, 0)
    _check_deadline(deadline)
    metadata = {
        "board_cards": list(board), "public_history": list(view.public_history),
        "actor": view.actor, "pot_chips": view.pot, "stacks_chips": list(view.stacks),
        "contributions_chips": list(view.contributions), "root_actions": list(root_actions),
        "action_menu": list(view.action_menu), "max_raises": max_raises,
        "max_nodes": max_nodes, "tree_nodes": node_count, "terminal_nodes": terminal_count,
        "private_hands_per_player": len(holdings), "compatible_ordered_deals": int(compatible.sum()),
        "history_actions": observed_actions, "blueprint_inference_rows": oracle.rows,
        "range_model": "exact blueprint-self-play history posterior; zero likelihood floor",
        "card_only_model": "uniform compatible deals ignoring betting history; misspecification ablation",
        "range_joint_total_variation_from_card_only": float(.5 * np.abs(joint - card_only).sum()),
        "range_marginal_effective_hands": [float(1 / np.square(joint.sum(axis=axis)).sum())
                                            for axis in (1, 0)],
        "payoff_units": "player-0 net big blinds over the complete hand",
        "hand_domain": "all board-compatible holdings" if hands is None else "restricted test subset",
    }
    return RiverPosition(RiverGame(root=root, joint=_freeze(joint)), _freeze(card_only),
                         holdings, metadata)


def sample_position(blueprint, *, seed, position_index=0, max_attempts=10000,
                    deadline=None, game=None, max_raises=2, max_nodes=256, hands=None):
    """Freeze the first eligible river root in deterministic full-menu self-play.

    Each position has an independent seed stream, so worker scheduling cannot
    change its candidate deals or actions. Rejected hands are counted, and no
    actual private cards are included in the returned metadata.
    """
    if any(type(value) is not int or value < 0 for value in (seed, position_index)):
        raise PositionBuildError("seed and position_index must be nonnegative integers")
    if type(max_attempts) is not int or max_attempts < 1:
        raise PositionBuildError("max_attempts must be a positive integer")
    position_seed = int(np.random.SeedSequence([seed, position_index, 20261206])
                        .generate_state(1, dtype=np.uint64)[0])
    rng = random.Random(position_seed)
    game = load_hunl_game() if game is None else game
    oracle = BlueprintOracle(blueprint, capacity=50000)
    oracle.deadline = deadline
    for attempt in range(1, max_attempts + 1):
        _check_deadline(deadline)
        state = game.new_initial_state()
        for _ in range(game.max_game_length() + 16):
            _check_deadline(deadline)
            if state.is_terminal():
                break
            if state.is_chance_node():
                state.apply_action(draw(rng, dict(state.chance_outcomes())))
                continue
            view = state.decision_view()
            if view.street == 3:
                if (min(view.stacks) > 0 and view.min_raise_to is not None
                        and len(_restricted_actions(view, 0, max_raises)) >= 2):
                    result = build_position(state, blueprint, max_raises=max_raises,
                        max_nodes=max_nodes, deadline=deadline, hands=hands)
                    metadata = dict(result.metadata, generation_seed=seed,
                                    position_index=position_index, position_seed=position_seed,
                                    attempts=attempt, candidates=attempt,
                                    generation="first eligible river decision in full-menu blueprint self-play")
                    return replace(result, metadata=metadata)
                break
            try:
                probabilities = oracle.probabilities(view)
            except SearchBudgetExpired as exc:
                raise PositionBudgetExpired("River self-play deadline elapsed") from exc
            state.apply_action(draw(rng, probabilities))
        else:
            raise PositionBuildError("Blueprint self-play exceeded the engine hand-length bound")
    raise PositionBuildError(f"No eligible river root in {max_attempts} blueprint self-play hands")
