"""Full-range terminal search on the turn and river.

Every sweep updates every board-compatible private holding. River sweeps are
alternating CFR+ with delayed linear averaging. Turn sweeps use *signed* linear
CFR and sample one public river card for the entire sweep. The proposal is
uniform over 48 cards (before private-card removal), so compatible terminal
branches receive importance 48/44. Both players' turn updates use the same
frozen strategy profile; clipping sampled regrets would introduce bias.

This is an unsafe public-belief solve in a restricted betting abstraction, not
an implementation of Modicum's safety gadget. Terminal values are exact; no
learned or rolled-out leaf values are substituted when a budget expires.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import copy
import time

import numpy as np

from .modicum import HANDS, HAND_ARRAY, public_context, rebuild_public
from .search_cfr import SearchBudgetExpired
from .strategic_features import rank_cards


RESTRICTED_ACTIONS = frozenset(("fold", "check_call", "half_pot", "pot", "all_in"))


class RangeSearchLimit(RuntimeError):
    """A structural limit prevented constructing the actual terminal game."""


class HandKernel:
    """Exact blocker-aware terminal contractions without an H by H matrix.

    Rank groups allow global and per-card prefix sums. Inclusion/exclusion
    removes opponent holdings sharing either private card, counting the
    identical holding back once. Complexity is O(H + 52 R), R <= H.
    """
    def __init__(self, board, hands=HAND_ARRAY):
        self.board = tuple(int(c) for c in board)
        self.hands = np.asarray(hands, dtype=np.int16)
        if self.hands.ndim != 2 or self.hands.shape[1] != 2:
            raise ValueError("Expected an H by 2 hand array")
        if (len(set(map(tuple, self.hands.tolist()))) != len(self.hands)
                or (self.hands[:, 0] >= self.hands[:, 1]).any()
                or (self.hands < 0).any() or (self.hands >= 52).any()):
            raise ValueError("Hands must be unique sorted pairs of distinct cards")
        if (len(self.board) not in (4, 5) or len(set(self.board)) != len(self.board)
                or any(c < 0 or c >= 52 for c in self.board)):
            raise ValueError("A four- or five-card board is required")
        self.valid = ~np.isin(self.hands, self.board).any(axis=1)
        self.groups = None
        self.rank_count = 0
        if len(self.board) == 5:
            ranks = rank_cards(np.column_stack((self.hands[self.valid],
                        np.tile(self.board, (int(self.valid.sum()), 1)))))[0]
            _, inverse = np.unique(ranks, return_inverse=True)
            self.groups = np.zeros(len(self.hands), dtype=np.int32)
            self.groups[self.valid] = inverse
            self.rank_count = int(inverse.max()) + 1 if len(inverse) else 0
            self._card_bins = np.concatenate((self.hands[:, 0] * self.rank_count + self.groups,
                                             self.hands[:, 1] * self.rank_count + self.groups))

    def compatible_mass(self, weights):
        w = np.asarray(weights, dtype=np.float64) * self.valid
        by_card = np.bincount(self.hands.ravel(), weights=np.repeat(w, 2), minlength=52)
        result = w.sum() - by_card[self.hands[:, 0]] - by_card[self.hands[:, 1]] + w
        return result * self.valid

    def showdown(self, weights, *, player, spent):
        """Counterfactual own-seat bb values for every holding against weights."""
        if self.groups is None:
            raise ValueError("Showdown requires all five board cards")
        if player not in (0, 1):
            raise ValueError("player must be 0 or 1")
        w = np.asarray(weights, dtype=np.float64) * self.valid
        k, g = self.rank_count, self.groups
        counts = np.bincount(g, weights=w, minlength=k)
        card_counts = np.bincount(self._card_bins, weights=np.tile(w, 2),
                                 minlength=52 * k).reshape(52, k)
        prefix = np.concatenate(([0.], np.cumsum(counts)))
        card_prefix = np.concatenate((np.zeros((52, 1)), np.cumsum(card_counts, axis=1)), axis=1)
        first, second = self.hands.T
        weaker = prefix[g] - card_prefix[first, g] - card_prefix[second, g]
        equal = counts[g] - card_counts[first, g] - card_counts[second, g] + w
        stronger = self.compatible_mass(w) - weaker - equal
        own, other = float(spent[player]) / 100., float(spent[1 - player]) / 100.
        return (other * weaker - own * stronger + (other - own) * .5 * equal) * self.valid


@dataclass
class _Node:
    kind: str
    state: object
    board: tuple
    player: int = -1
    actions: tuple = ()
    context: tuple | None = None
    children: dict = field(default_factory=dict)
    folder: int | None = None
    spent: tuple | None = None
    history: tuple = ()
    default: np.ndarray | None = None
    regrets: np.ndarray | None = None
    strategy_sum: np.ndarray | None = None
    fixed: bool = False
    sweeps: int = 0
    average_sweeps: int = 0


class RangeSearch:
    """A finite full-range solve whose private-hand domain is always global.

    ``reach`` contains two factored public-belief ranges in global HANDS order.
    ``oracle.many(views)`` returns dictionaries indexed by learner menu action.
    Future-river nodes in turn search explicitly initialize uniformly by
    default, avoiding tens of thousands of neural rows before useful learning.
    ``fixed_policies`` optionally maps public_context to (action_ids, HxA rows).
    """
    def __init__(self, game, public_state, reach, oracle, *, seed=0, max_raises=2,
                 max_nodes=32768, average_delay=16, deadline=None,
                 fixed_policies=None, future_initialization="uniform"):
        if type(max_raises) is not int or max_raises < 0:
            raise ValueError("max_raises must be a nonnegative integer")
        if type(max_nodes) is not int or max_nodes < 1:
            raise ValueError("max_nodes must be positive")
        if type(average_delay) is not int or average_delay < 0:
            raise ValueError("average_delay must be nonnegative")
        if future_initialization not in ("uniform", "blueprint"):
            raise ValueError("future_initialization must be uniform or blueprint")
        if public_state.is_terminal() or public_state.is_chance_node():
            raise ValueError("Search needs a live public turn or river decision")
        view = public_state.decision_view()
        if view.street not in (2, 3) or len(view.board_cards) not in (4, 5):
            raise ValueError("RangeSearch supports turn and river decisions")
        self.game, self.oracle = game, oracle
        self.board = tuple(view.board_cards)
        self.street = view.street
        self.max_raises, self.max_nodes = max_raises, max_nodes
        self.average_delay, self.deadline = average_delay, deadline
        self.future_initialization = future_initialization
        self.fixed_policies = {} if fixed_policies is None else fixed_policies
        self.rng = np.random.default_rng(seed)
        self.reach = np.asarray(reach, dtype=np.float64).copy()
        if (self.reach.shape != (2, len(HANDS)) or not np.isfinite(self.reach).all()
                or (self.reach < 0).any()):
            raise ValueError("reach must contain two finite nonnegative global hand ranges")
        self.kernels = {self.board: HandKernel(self.board)}
        self.reach *= self.kernels[self.board].valid
        masses = self.reach.sum(axis=1)
        if (masses <= 0).any():
            raise ValueError("A range has zero board-compatible mass")
        self.reach /= masses[:, None]
        self.joint_mass = float(self.reach[0] @ self.kernels[self.board].compatible_mass(self.reach[1]))
        if self.joint_mass <= 0:
            raise ValueError("Ranges have no compatible private-hand deals")
        self.nodes = {}
        self.node_count = 0
        self.iterations = 0
        self.board_counts = {card: 0 for card in range(52) if card not in self.board}
        self.last_stop = "not_started"
        self.started = time.monotonic()
        dummy = tuple(c for c in range(52) if c not in self.board)[:4]
        # Discard all live holes before creating any tree, including cache keys.
        state = rebuild_public(game, view.public_history, self.board, (dummy[:2], dummy[2:]))
        self.root = self._build(state, raises=0)
        self.actions = self.root.actions
        self.root_context = self.root.context

    def _check(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise SearchBudgetExpired()

    def _kernel(self, board):
        if board not in self.kernels:
            self._check()
            self.kernels[board] = HandKernel(board)
            self._check()
        return self.kernels[board]

    def _default(self, view, actions):
        mask = self._kernel(tuple(view.board_cards)).valid
        rows = np.full((len(HANDS), len(actions)), 1 / len(actions), dtype=np.float64)
        context = public_context(view)
        if context in self.fixed_policies:
            fixed_actions, fixed_rows = self.fixed_policies[context]
            fixed_rows = np.asarray(fixed_rows, dtype=np.float64)
            if fixed_rows.shape != (len(HANDS), len(fixed_actions)):
                raise ValueError("A fixed policy has an incorrect shape")
            rows[:] = 0
            for column, action in enumerate(actions):
                if action in fixed_actions:
                    rows[:, column] = fixed_rows[:, tuple(fixed_actions).index(action)]
        elif view.street == self.street or self.future_initialization == "blueprint":
            indices = np.flatnonzero(mask)
            self._check()
            predictions = []
            for start in range(0, len(indices), 256):
                self._check()
                predictions.extend(self.oracle.many([replace(view, hole_cards=HANDS[i])
                                                     for i in indices[start:start + 256]]))
            self._check()
            rows[indices] = [[row.get(action, 0.) for action in actions] for row in predictions]
        if not np.isfinite(rows).all() or (rows < 0).any():
            raise ValueError("Invalid initial policy probabilities")
        masses = rows.sum(axis=1)
        if (masses[mask] <= 0).any():
            # A valid deterministic blueprint may put all mass on an omitted
            # raise. No faithful conditional prior exists on this abstraction;
            # reject the local game so the caller can play the full blueprint.
            raise RangeSearchLimit("Initial policy has zero mass on the restricted menu")
        rows /= np.where(masses > 0, masses, 1.)[:, None]
        rows[~mask] = 0
        return rows

    def _legal_search_actions(self, view, raises):
        """Restricted training menu; diagnostic subclasses may override it."""
        return tuple(a for a, legal in enumerate(view.legal_mask)
                     if legal and view.action_menu[a] in RESTRICTED_ACTIONS
                     and (raises < self.max_raises or view.native_actions[a] in (0, 1)))

    def _build(self, state, raises, folder=None):
        self._check()
        if self.node_count >= self.max_nodes:
            raise RangeSearchLimit(f"Terminal game exceeds max_nodes={self.max_nodes}")
        self.node_count += 1
        board = tuple(state._cards[4:])
        if state.is_terminal():
            if folder is None and len(board) != 5:
                raise RangeSearchLimit("A non-fold terminal lacks a complete board")
            return _Node("terminal", None, board, folder=folder, spent=state._spent(),
                         history=tuple(state._public_history))
        if state.is_chance_node():
            if self.street != 2 or len(board) != 4:
                raise RangeSearchLimit("Only the single turn-to-river chance event is supported")
            return _Node("chance", state, board)
        view = state.decision_view()
        actions = self._legal_search_actions(view, raises)
        if not actions:
            raise RangeSearchLimit("A betting node has no legal restricted actions")
        context = public_context(view)
        node = _Node("decision", state, board, player=view.actor, actions=actions,
                     context=context, history=tuple(state._public_history), default=self._default(view, actions),
                     fixed=context in self.fixed_policies)
        node.regrets = np.zeros_like(node.default)
        node.strategy_sum = np.zeros_like(node.default)
        self.nodes[context] = node
        for action in actions:
            native = view.native_actions[action]
            node.children[action] = self._build(state.child(action), raises + (native >= 2),
                                                view.actor if native == 0 else None)
        # All future transitions are represented by the completed children.
        # Retaining one native OpenSpiel object per public node wastes memory.
        node.state = None
        return node

    def _chance_child(self, node, card):
        if card not in node.children:
            board = (*node.board, card)
            dummy = tuple(c for c in range(52) if c not in board)[:4]
            # Public reconstruction must not reject a sampled card merely
            # because a placeholder private holding happened to contain it.
            state = rebuild_public(self.game, node.state._public_history, node.board,
                                   (dummy[:2], dummy[2:]))
            state.apply_native_action(card)
            old_keys, old_count = set(self.nodes), self.node_count
            try:
                node.children[card] = self._build(state, raises=0)
            except (SearchBudgetExpired, RangeSearchLimit):
                for key in set(self.nodes) - old_keys:
                    del self.nodes[key]
                self.node_count = old_count
                raise
        return node.children[card]

    @staticmethod
    def _matching(node, regrets=None):
        if node.fixed:
            return node.default
        positive = np.maximum(node.regrets if regrets is None else regrets, 0)
        mass = positive.sum(axis=1)
        return np.divide(positive, mass[:, None], out=node.default.copy(),
                         where=mass[:, None] > 0)

    def _profile(self):
        return {key: self._matching(node) for key, node in self.nodes.items()}

    def _walk(self, node, player, own_reach, opponent_reach, profile, card, pending, chance=1.):
        self._check()
        if node.kind == "terminal":
            kernel = self._kernel(node.board)
            if node.folder is not None:
                spent = node.spent
                payoff = (-spent[player] if node.folder == player else spent[1-player]) / 100.
                return chance * payoff * kernel.compatible_mass(opponent_reach)
            return chance * kernel.showdown(opponent_reach, player=player, spent=node.spent)
        if node.kind == "chance":
            child = self._chance_child(node, card)
            # q(card)=1/48 while p(card|both private holdings)=1/44.
            valid = self._kernel(child.board).valid
            return self._walk(child, player, own_reach * valid, opponent_reach * valid,
                              profile, card, pending, chance * 48. / 44.)
        if node.context not in profile:
            profile[node.context] = self._matching(node)
        sigma = profile[node.context]
        if node.player == player:
            values = np.column_stack([self._walk(node.children[action], player,
                         own_reach * sigma[:, column], opponent_reach, profile, card, pending, chance)
                         for column, action in enumerate(node.actions)])
            value = (sigma * values).sum(axis=1)
            delta = values - value[:, None]
            average = own_reach[:, None] * sigma
            pending[node.context] = (delta, average)
            return value
        result = np.zeros(len(HANDS), dtype=np.float64)
        for column, action in enumerate(node.actions):
            result += self._walk(node.children[action], player, own_reach,
                                  opponent_reach * sigma[:, column], profile, card, pending, chance)
        return result

    def advance(self, iterations, deadline=None):
        """Complete at most ``iterations`` additional sweeps, atomically by pair."""
        if type(iterations) is not int or iterations < 0:
            raise ValueError("iterations must be a nonnegative integer")
        if deadline is not None:
            self.deadline = deadline
        stop = "iteration_budget"
        for _ in range(iterations):
            rng_state = copy.deepcopy(self.rng.bit_generator.state)
            try:
                self._check()
                card = (int(self.rng.choice(tuple(self.board_counts))) if self.street == 2 else None)
                # Only this sampled public board is visited. Materializing
                # policies for all 48 cached boards wastes memory and time.
                profile = {}
                first, second = {}, {}
                own = self._kernel(self.board).valid.astype(np.float64)
                self._walk(self.root, 0, own, self.reach[1], profile, card, first)
                if self.street == 3:
                    # Provisional first-seat updates; an expired second traversal
                    # discards both players' regrets and averages for this sweep.
                    for key, (delta, _) in first.items():
                        node = self.nodes[key]
                        profile[key] = self._matching(node, np.maximum(node.regrets + delta, 0))
                self._walk(self.root, 1, own, self.reach[0], profile, card, second)
                self._check()
            except SearchBudgetExpired:
                self.rng.bit_generator.state = rng_state
                stop = "deadline"
                break
            except RangeSearchLimit:
                self.rng.bit_generator.state = rng_state
                stop = "structural_limit"
                break
            t = self.iterations + 1
            updates = {**first, **second}
            if any(not np.isfinite(delta).all() or not np.isfinite(average).all()
                   for delta, average in updates.values()):
                self.rng.bit_generator.state = rng_state
                stop = "nonfinite_update"
                break
            for key, (delta, average) in updates.items():
                node = self.nodes[key]
                if not node.fixed:
                    if self.street == 3:
                        node.regrets = np.maximum(node.regrets + delta, 0)
                    else:
                        node.regrets += t * delta
                weight = max(0, t - self.average_delay)
                if weight:
                    node.strategy_sum += weight * average
                    node.average_sweeps += 1
                node.sweeps += 1
            self.iterations = t
            if card is not None:
                self.board_counts[card] += 1
        self.last_stop = stop
        return self.diagnostics()

    def root_policy(self):
        return self._average(self.root)

    def _average(self, node):
        mass = node.strategy_sum.sum(axis=1)
        return np.divide(node.strategy_sum, mass[:, None], out=node.default.copy(),
                         where=mass[:, None] > 0)

    def policies(self):
        """Copy averaged rows for nodes with completed learning only."""
        return {key: (node.actions, self._average(node)) for key, node in self.nodes.items()
                if node.average_sweeps}

    def river_certificate(self, deadline=None):
        """Exact restricted-game NashConv for averaged search and its blueprint.

        Best responses maximize independently at each *own-hand information
        set*. They never observe the opponent's private holding. Root values
        integrate against the factored ranges with exact blockers and normalize
        by their compatible joint mass. No private-hand pair matrix is built.

        Returns None if the independent certificate deadline expires. This
        measures complete continuation profiles in this restricted river game;
        it is not a safety guarantee for a root mixture or subsequent re-solves.
        """
        if self.street != 3:
            raise ValueError("An exact river certificate requires a river root")
        if deadline is not None and not np.isfinite(deadline):
            raise ValueError("Certificate deadline must be finite")
        started = time.monotonic()

        def check():
            if deadline is not None and time.monotonic() >= deadline:
                raise SearchBudgetExpired()

        def walk(node, player, opponent_reach, profile, best_response):
            check()
            if node.kind == "terminal":
                kernel = self.kernels[node.board]
                if node.folder is not None:
                    payoff = (-node.spent[player] if node.folder == player
                              else node.spent[1 - player]) / 100.
                    return payoff * kernel.compatible_mass(opponent_reach)
                return kernel.showdown(opponent_reach, player=player, spent=node.spent)
            if node.kind != "decision":
                raise RangeSearchLimit("Exact river certificate encountered chance")
            sigma = profile[node.context]
            if node.player == player:
                values = np.column_stack([walk(node.children[action], player,
                    opponent_reach, profile, best_response) for action in node.actions])
                return values.max(axis=1) if best_response else (sigma * values).sum(axis=1)
            values = np.zeros(len(HANDS))
            for column, action in enumerate(node.actions):
                values += walk(node.children[action], player, opponent_reach * sigma[:, column],
                               profile, best_response)
            return values

        def value(profile, player, best_response=False):
            conditional = walk(self.root, player, self.reach[1-player], profile, best_response)
            return float(self.reach[player] @ conditional / self.joint_mass)

        try:
            check()
            profiles = {"search": {key: self._average(node) for key, node in self.nodes.items()},
                        "blueprint": {key: node.default for key, node in self.nodes.items()}}
            result = {}
            for label, profile in profiles.items():
                expected = value(profile, 0)
                best = [value(profile, player, True) for player in (0, 1)]
                if not np.isfinite([expected, *best]).all():
                    raise FloatingPointError("Nonfinite exact river certificate")
                result[f"{label}_expected_p0_bb"] = expected
                result[f"{label}_best_response_values_bb"] = best
                # Only remove possible roundoff below the mathematical zero.
                nash_conv = float(sum(best))
                if nash_conv < -1e-8:
                    raise FloatingPointError("Exact river NashConv was materially negative")
                result[f"{label}_nash_conv_bb"] = max(0., nash_conv)
            check()
        except SearchBudgetExpired:
            return None
        result.update({"status": "complete",
                       "scope": "exact full-range restricted terminal river continuation game",
                       "root_private_hands": int(self.kernels[self.board].valid.sum()),
                       "compatible_joint_mass": self.joint_mass,
                       "nash_conv_change_bb": result["search_nash_conv_bb"]
                                              - result["blueprint_nash_conv_bb"],
                       "elapsed_seconds": time.monotonic() - started})
        return result

    def diagnostics(self):
        memory = sum(node.default.nbytes + node.regrets.nbytes + node.strategy_sum.nbytes
                     for node in self.nodes.values())
        valid = self._kernel(self.board).valid
        counts = list(self.board_counts.values()) if self.street == 2 else []
        return {"solver": "full_range_cfr_plus" if self.street == 3 else "public_chance_linear_cfr",
                "iterations": self.iterations, "root_sweeps": self.root.sweeps,
                "root_average_sweeps": self.root.average_sweeps,
                "root_private_hands": int(valid.sum()),
                "root_hand_updates": self.root.sweeps * int(valid.sum()),
                "decision_nodes": len(self.nodes), "tree_nodes": self.node_count,
                "table_bytes": memory, "average_delay": self.average_delay,
                "turn_board_counts": {str(card): count for card, count in self.board_counts.items()}
                                     if self.street == 2 else {},
                "turn_distinct_boards": sum(count > 0 for count in self.board_counts.values())
                                         if self.street == 2 else 0,
                "turn_board_min_sweeps": min(counts) if counts else 0,
                "turn_board_mean_sweeps": float(np.mean(counts)) if counts else 0.,
                "turn_board_median_sweeps": float(np.median(counts)) if counts else 0.,
                "turn_boards_at_least_four_sweeps": sum(count >= 4 for count in counts),
                "chance_importance": 48 / 44 if self.street == 2 else 1.,
                "future_initialization": self.future_initialization,
                "stopped_reason": self.last_stop, "elapsed_seconds": time.monotonic() - self.started}
