"""Full-range early-street CFR with a bilateral hidden continuation portfolio.

The explicit public tree ends immediately before the next public card, after
the *entire* current betting round. Every boundary has two independent HxK
information-set tables. A player's continuation choice observes their own
holding and the boundary public history, never the other choice or holding.

Values are total player returns in big blinds. Folds use exact public chip
settlement; chance-boundary values come from the supplied learned operator.
Certificates concern this finite learned game, not exploitability in HUNL.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
import time

import numpy as np

from .continuation_portfolio import Boundary, compatible_contract
from .modicum import HANDS, HAND_ARRAY, public_context, rebuild_public
from .range_search import HandKernel, RangeSearchLimit
from .search_cfr import SearchBudgetExpired


class BlockerKernel:
    """Exact compatible mass on the complete private-hand domain, any street."""

    def __init__(self, board):
        self.board = tuple(board)
        if (len(self.board) not in (0, 3, 4, 5)
                or len(set(self.board)) != len(self.board)
                or any(type(c) is not int or not 0 <= c < 52 for c in self.board)):
            raise ValueError("Expected a valid public Hold'em board")
        self.valid = ~np.isin(HAND_ARRAY, self.board).any(axis=1)

    def compatible_mass(self, weights):
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (len(HANDS),):
            raise ValueError("Expected one weight for every global private hand")
        weights = weights * self.valid
        by_card = np.bincount(HAND_ARRAY.ravel(), weights=np.repeat(weights, 2), minlength=52)
        result = (weights.sum() - by_card[HAND_ARRAY[:, 0]]
                  - by_card[HAND_ARRAY[:, 1]] + weights)
        # Inclusion/exclusion can leave tiny negative roundoff for sparse ranges.
        return np.maximum(result, 0.) * self.valid


@dataclass
class _Policy:
    player: int
    actions: tuple
    default: np.ndarray
    blueprint: np.ndarray
    fixed: bool = False
    regrets: np.ndarray | None = None
    strategy_sum: np.ndarray | None = None
    sweeps: int = 0
    average_sweeps: int = 0


@dataclass
class _PublicNode:
    kind: str
    board: tuple
    history: tuple
    context: tuple | None = None
    policy: _Policy | None = None
    children: dict = field(default_factory=dict)
    folder: int | None = None
    spent: tuple | None = None
    boundary: Boundary | None = None
    factors: tuple | None = None
    choices: tuple = ()

    def __getattr__(self, name):
        # Public betting nodes retain the familiar RangeSearch table interface.
        if name in ("player", "actions", "default", "regrets", "strategy_sum",
                    "fixed", "sweeps", "average_sweeps") and self.policy is not None:
            return getattr(self.policy, name)
        raise AttributeError(name)


class PortfolioRangeSearch:
    """Native-action, all-hand alternating CFR+ on one complete betting round.

    ``oracle.many`` returns learner-menu probabilities. In contrast, all policy
    maps, required actions and returned betting policies use native engine IDs.
    ``payoff.factors(Boundary)`` supplies two HxKxR arrays whose dot product is
    player zero's return. Every completed sweep visits every policy table and
    every board-compatible holding, including holdings with zero root reach.
    """

    def __init__(self, game, public_state, reach, oracle, payoff, *, seed=0,
                 max_raises=2, max_nodes=4096, average_delay=16, deadline=None,
                 fixed_policies=None, required_actions=None, policy_prior=None,
                 warm_start_weight=15., max_table_bytes=2 * 1024**3, threads=1):
        del seed  # There is no private-hand, board, or public-tree sampling.
        for name, value, minimum in (("max_raises", max_raises, 0),
                                      ("max_nodes", max_nodes, 1),
                                      ("average_delay", average_delay, 0),
                                      ("max_table_bytes", max_table_bytes, 1),
                                      ("threads", threads, 1)):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not np.isfinite(warm_start_weight) or warm_start_weight < 0:
            raise ValueError("warm_start_weight must be finite and nonnegative")
        if deadline is not None and not np.isfinite(deadline):
            raise ValueError("deadline must be finite")
        if public_state.is_terminal() or public_state.is_chance_node():
            raise ValueError("Portfolio search requires a live betting decision")
        view = public_state.decision_view()
        if view.street not in (0, 1) or len(view.board_cards) not in (0, 3):
            raise ValueError("PortfolioRangeSearch supports preflop and flop decisions")
        self.game, self.oracle, self.payoff = game, oracle, payoff
        self.board, self.street = tuple(view.board_cards), view.street
        self.max_raises, self.max_nodes = max_raises, max_nodes
        self.average_delay, self.deadline = average_delay, deadline
        self.max_table_bytes, self.threads = max_table_bytes, threads
        self.warm_start_weight = float(warm_start_weight)
        self.fixed_policies = {} if fixed_policies is None else fixed_policies
        self.policy_prior = {} if policy_prior is None else policy_prior
        self.required_actions = {}
        for context, actions in ({} if required_actions is None else required_actions).items():
            actions = tuple(actions)
            if any(type(a) is not int or a < 0 for a in actions):
                raise ValueError("Required actions must be native nonnegative integers")
            self.required_actions[context] = tuple(sorted(set(actions)))
        self.kernel = BlockerKernel(self.board)
        self.kernels = {self.board: self.kernel}
        self.reach = np.asarray(reach, dtype=np.float64).copy()
        if (self.reach.shape != (2, len(HANDS)) or not np.isfinite(self.reach).all()
                or (self.reach < 0).any()):
            raise ValueError("reach must contain two finite nonnegative global hand ranges")
        self.reach *= self.kernel.valid
        masses = self.reach.sum(axis=1)
        if (masses <= 0).any():
            raise ValueError("A range has zero board-compatible mass")
        self.reach /= masses[:, None]
        self.joint_mass = float(self.reach[0] @ self.kernel.compatible_mass(self.reach[1]))
        if self.joint_mass <= 0:
            raise ValueError("Ranges have no compatible private-hand deals")
        self.started = time.monotonic()
        self.iterations, self.node_count, self._table_bytes = 0, 0, 0
        self.nodes, self.boundaries, self._tables = {}, {}, {}
        self._neural_cache = None
        self._executor = None
        self.last_stop = "not_started"
        self.reused_policy_nodes = 0
        # Strip both live private holdings before any tree/cache construction.
        dummy = tuple(c for c in range(52) if c not in self.board)[:4]
        state = rebuild_public(game, view.public_history, self.board, (dummy[:2], dummy[2:]))
        self.root = self._build(state, raises=0)
        self.actions, self.root_context = self.root.actions, self.root.context
        self._warm_start(self.root, self.reach)
        self.preparation_seconds = time.monotonic() - self.started

    def _check(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise SearchBudgetExpired()

    def _reserve(self, size):
        if self._table_bytes + size > self.max_table_bytes:
            raise RangeSearchLimit("Portfolio tables and factors exceed max_table_bytes")
        self._table_bytes += size

    @staticmethod
    def _project(actions, source_actions, source_rows):
        source_actions = tuple(source_actions)
        rows = np.asarray(source_rows, dtype=np.float64)
        if (rows.shape != (len(HANDS), len(source_actions))
                or len(set(source_actions)) != len(source_actions)):
            raise ValueError("A public strategy has incorrect global hand shape/actions")
        if not np.isfinite(rows).all() or (rows < 0).any():
            raise ValueError("A public strategy contains invalid probabilities")
        result = np.zeros((len(HANDS), len(actions)))
        for column, action in enumerate(actions):
            if action in source_actions:
                result[:, column] = rows[:, source_actions.index(action)]
        return result

    def _normalise(self, rows):
        if not np.isfinite(rows).all() or (rows < 0).any():
            raise ValueError("Initial policies must contain finite nonnegative probabilities")
        masses = rows.sum(axis=1)
        if (masses[self.kernel.valid] <= 0).any():
            raise RangeSearchLimit("Initial policy has zero mass in the native betting tree")
        rows /= np.where(masses > 0, masses, 1.)[:, None]
        rows[~self.kernel.valid] = 0.
        return rows

    def _default(self, view, actions):
        context = public_context(view)
        if context in self.fixed_policies:
            rows = self._normalise(self._project(actions, *self.fixed_policies[context]))
            return rows, rows
        rows = np.zeros((len(HANDS), len(actions)))
        indices = np.flatnonzero(self.kernel.valid)
        native_columns = {native: column for column, native in enumerate(actions)}
        fast = self._factored_blueprint(view, indices)
        if fast is not None:
            for native, column in native_columns.items():
                if native in view.native_actions:
                    rows[indices, column] = fast[:, view.native_actions.index(native)]
        else:
            for start in range(0, len(indices), 256):
                self._check()
                subset = indices[start:start + 256]
                predictions = self.oracle.many([replace(view, hole_cards=HANDS[i]) for i in subset])
                if len(predictions) != len(subset):
                    raise ValueError("Blueprint oracle returned the wrong number of rows")
                for index, prediction in zip(subset, predictions):
                    for menu, probability in prediction.items():
                        native = view.native_actions[menu]
                        if native in native_columns:
                            rows[index, native_columns[native]] += probability
        self._check()
        blueprint = self._normalise(rows)
        if context not in self.policy_prior:
            return blueprint, blueprint
        previous = self._project(actions, *self.policy_prior[context])
        rows = np.where((previous.sum(axis=1) > 0)[:, None], previous, blueprint)
        self.reused_policy_nodes += 1
        return self._normalise(rows), blueprint

    def _factored_blueprint(self, view, indices):
        """Exact v5 inference, with the invariant private-hand branches reused.

        The original encoder supplies every hand feature once. Only public
        economics and six explicit own-strength interactions change with bets;
        all six are recomputed here, including preflop equity interactions.
        Other checkpoint/encoder implementations use the ordinary batch oracle.
        """
        from .features import HUNLFeatureEncoder, StructuredHUNLMLP
        from . import strategic_features as strategic
        blueprint = getattr(self.oracle, "blueprint", None)
        encoder = getattr(blueprint, "feature_encoder", None)
        model = getattr(blueprint, "model", None)
        if (type(encoder) is not HUNLFeatureEncoder or type(model) is not StructuredHUNLMLP
                or encoder.encoder_id != "hunl_strategic_public_state_v5"
                or encoder.card_module is not strategic or model.layout.card_size != 208
                or model.layout.strategic_size != len(strategic.CARD_NAMES)):
            return None
        torch = blueprint._torch
        if self._neural_cache is None:
            chunks = []
            for start in range(0, len(indices), 256):
                self._check()
                chunks.extend(encoder.encode_decision(replace(view, hole_cards=HANDS[i]))
                              for i in indices[start:start+256])
            features = np.asarray(chunks, dtype=np.float32)
            split = model.layout.card_size
            cards = features[:, :split]
            own = features[:, split:split + model.layout.strategic_size].copy()
            with torch.inference_mode():
                card_branch = model.card_encoder(torch.as_tensor(cards))
                own_branch = model.strategic_encoder(torch.as_tensor(own))
            self._reserve(own.nbytes + sum(t.numel() * t.element_size()
                                          for t in (card_branch, own_branch)))
            self._neural_cache = own, card_branch, own_branch
        own, card_branch, own_branch = self._neural_cache
        economics = np.tile(strategic.betting_features(view, own[0]), (len(indices), 1))
        cost = min(view.to_call, view.stacks[view.actor])
        called_pot = view.pot + cost
        effective = min(view.stacks[view.actor] - cost, view.stacks[1-view.actor])
        odds, risk = cost / called_pot, cost / max(view.stacks[view.actor], 1)
        share = effective / (called_pot + effective)
        for offset, name, flag in ((8, "current_pot_share", "strength_available"),
                                   (11, "preflop_equity", "preflop_equity_available")):
            strength = own[:, strategic.CARD_NAMES.index(name)].astype(np.float64)
            available = (own[:, strategic.CARD_NAMES.index(flag)] != 0) & (view.player == view.actor)
            economics[:, offset] = np.where(available, strength - odds, 0.)
            economics[:, offset+1] = np.where(available, strength * risk, 0.)
            economics[:, offset+2] = np.where(available, strength * share, 0.)
        context = np.concatenate((np.tile(encoder._context(view), (len(indices), 1)), economics),
                                 axis=1).astype(np.float32)
        self._check()
        with torch.inference_mode():
            context_branch = model.context_encoder(torch.as_tensor(context))
            logits = model.output(model.trunk(torch.cat((card_branch, context_branch, own_branch), dim=-1)))
            mask = torch.as_tensor(view.legal_mask, dtype=torch.bool)
            probabilities = torch.softmax(logits.masked_fill(~mask, -1e21), dim=-1).cpu().numpy()
        probabilities = probabilities.astype(np.float64)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        self.oracle.rows += len(indices)
        return probabilities

    def _policy(self, key, player, actions, default, blueprint=None, fixed=False):
        blueprint = default if blueprint is None else blueprint
        self._reserve(default.nbytes * (3 + int(blueprint is not default)))
        table = _Policy(player, tuple(actions), default, blueprint, fixed,
                        np.zeros_like(default),
                        np.zeros_like(default))
        self._tables[key] = table
        return table

    def _build(self, state, raises, folder=None):
        self._check()
        if self.node_count >= self.max_nodes:
            raise RangeSearchLimit(f"Portfolio public tree exceeds max_nodes={self.max_nodes}")
        self.node_count += 1
        board, history = tuple(state._cards[4:]), tuple(state._public_history)
        if state.is_terminal():
            if folder is None and len(board) != 5:
                raise RangeSearchLimit("A non-fold terminal lacks a complete public board")
            return _PublicNode("terminal", board, history, folder=folder, spent=state._spent())
        if state.is_chance_node():
            if board != self.board:
                raise RangeSearchLimit("Portfolio boundary must precede the next public card")
            boundary = Boundary.from_state(state)
            raw = self.payoff.factors(boundary)
            if not isinstance(raw, (tuple, list)) or len(raw) != 2:
                raise ValueError("Payoff factors must be a pair of HxKxR arrays")
            factors = tuple(np.asarray(factor, dtype=np.float64) for factor in raw)
            if (any(f.ndim != 3 or f.shape[0] != len(HANDS) or min(f.shape[1:]) < 1
                    or not np.isfinite(f).all() for f in factors)
                    or factors[0].shape[2] != factors[1].shape[2]):
                raise ValueError("Payoff factors must have finite compatible HxKxR shapes")
            factors = tuple(np.where(self.kernel.valid[:, None, None], f, 0.) for f in factors)
            if min(state._spent()) == 20000:
                # No policy can affect a runout after both seats are all-in.
                factors = tuple(np.broadcast_to(f[:, :1, :], f.shape) for f in factors)
            self._reserve(sum(f.nbytes for f in factors))
            choices = []
            for player, factor in enumerate(factors):
                default = np.zeros(factor.shape[:2])
                default[self.kernel.valid, 0] = 1.  # Continuation zero is the blueprint.
                key = ("continuation", boundary, player)
                choices.append(self._policy(key, player, range(factor.shape[1]), default))
            node = _PublicNode("boundary", board, history, spent=state._spent(),
                               boundary=boundary, factors=factors, choices=tuple(choices))
            self.boundaries[boundary] = node
            self._check()
            return node
        view = state.decision_view()
        if view.street != self.street:
            raise RangeSearchLimit("Current-round public tree crossed its chance boundary")
        context = public_context(view)
        required = set(self.required_actions.get(context, ()))
        if context in self.fixed_policies:
            ids, rows = self.fixed_policies[context]
            validated = self._project(tuple(ids), ids, rows)
            required.update(action for action, mass in zip(ids, validated.sum(axis=0)) if mass > 0)
        fold, call, minimum, maximum = state._bounds()

        def legal(action):
            return ((action == 0 and fold) or (action == 1 and call)
                    or (action >= 2 and minimum is not None and minimum <= action <= maximum))

        if any(not legal(a) for a in required):
            raise RangeSearchLimit("An exact required public action is illegal at its context")
        candidates = set(a for a in view.native_actions if a is not None) | required
        actions = tuple(sorted(a for a in candidates
                               if legal(a) and (a < 2 or raises < self.max_raises or a in required)))
        if not actions:
            raise RangeSearchLimit("A native betting node has no actions")
        default, blueprint = self._default(view, actions)
        table = self._policy(context, view.actor, actions, default, blueprint,
                             context in self.fixed_policies)
        node = _PublicNode("decision", board, history, context=context, policy=table)
        self.nodes[context] = node
        for action in actions:
            child = state.clone()
            child.apply_native_action(action)
            node.children[action] = self._build(child, raises + (action >= 2),
                                               view.actor if action == 0 else None)
        return node

    def _warm_start(self, node, reaches):
        """A policy prior measured in the same counterfactual units as regret.

        Opponent public reach can be tiny far down the betting tree. Scaling
        the pseudoregret by compatible opponent mass gives all nodes the same
        prior weight in conditional big-blind units instead of freezing rare
        branches behind an absolute 15-bb counterfactual regret barrier.
        """
        self._check()
        if node.kind == "terminal":
            return
        tables = node.choices if node.kind == "boundary" else (node.policy,)
        for table in tables:
            if not table.fixed:
                mass = self.kernel.compatible_mass(reaches[1-table.player])
                table.regrets[:] = self.warm_start_weight * table.default * mass[:, None]
        if node.kind == "decision":
            for column, action in enumerate(node.actions):
                child_reaches = reaches.copy()
                child_reaches[node.player] *= node.default[:, column]
                self._warm_start(node.children[action], child_reaches)

    @staticmethod
    def _matching(table, regrets=None):
        if table.fixed:
            return table.default
        positive = np.maximum(table.regrets if regrets is None else regrets, 0.)
        mass = positive.sum(axis=1)
        return np.divide(positive, mass[:, None], out=table.default.copy(),
                         where=mass[:, None] > 0)

    @staticmethod
    def _average(table):
        mass = table.strategy_sum.sum(axis=1)
        return np.divide(table.strategy_sum, mass[:, None], out=table.default.copy(),
                         where=mass[:, None] > 0)

    def _terminal(self, node, player, opponent_reach):
        if node.folder is not None:
            value = (-node.spent[player] if node.folder == player else node.spent[1-player]) / 100.
            return value * self.kernel.compatible_mass(opponent_reach)
        if node.board not in self.kernels:
            self.kernels[node.board] = HandKernel(node.board)
        return self.kernels[node.board].showdown(opponent_reach, player=player, spent=node.spent)

    def _boundary_values(self, node, player, opponent_reach, profile):
        opponent_key = ("continuation", node.boundary, 1-player)
        return compatible_contract(node.factors[player], node.factors[1-player],
                                   opponent_reach[:, None] * profile[opponent_key],
                                   node.board, player=player)

    def _walk(self, node, player, own_reach, opponent_reach, profile, pending):
        self._check()
        if node.kind == "terminal":
            return self._terminal(node, player, opponent_reach)
        if node.kind == "boundary":
            key = ("continuation", node.boundary, player)
            sigma = profile[key]
            values = self._boundary_values(node, player, opponent_reach, profile)
            value = (sigma * values).sum(axis=1)
            pending[key] = (values - value[:, None], own_reach[:, None] * sigma)
            return value
        sigma = profile[node.context]
        if node is self.root and self._executor is not None and len(node.actions) > 1:
            # Child public histories are disjoint; all workers use the same
            # immutable strategy profile and accumulate separate pending tables.
            # NumPy's numeric kernels release the GIL. Ordered collection keeps
            # sums and updates bit-identical to the single-thread traversal.
            def child_walk(item):
                column, action = item
                child_pending = {}
                own = own_reach * sigma[:, column] if node.player == player else own_reach
                other = opponent_reach if node.player == player else opponent_reach * sigma[:, column]
                value = self._walk(node.children[action], player, own, other, profile, child_pending)
                return value, child_pending

            results = list(self._executor.map(child_walk, enumerate(node.actions)))
            for _, updates in results:
                pending.update(updates)
            if node.player == player:
                values = np.column_stack([value for value, _ in results])
                value = (sigma * values).sum(axis=1)
                pending[node.context] = (values - value[:, None], own_reach[:, None] * sigma)
                return value
            value = np.zeros(len(HANDS))
            for child_value, _ in results:
                value += child_value
            return value
        if node.player == player:
            values = np.column_stack([self._walk(node.children[action], player,
                        own_reach * sigma[:, column], opponent_reach, profile, pending)
                        for column, action in enumerate(node.actions)])
            value = (sigma * values).sum(axis=1)
            pending[node.context] = (values - value[:, None], own_reach[:, None] * sigma)
            return value
        value = np.zeros(len(HANDS))
        for column, action in enumerate(node.actions):
            value += self._walk(node.children[action], player, own_reach,
                               opponent_reach * sigma[:, column], profile, pending)
        return value

    def advance(self, iterations, deadline=None):
        """Commit only complete alternating two-player sweeps, even on timeout."""
        if type(iterations) is not int or iterations < 0:
            raise ValueError("iterations must be a nonnegative integer")
        if deadline is not None:
            if not np.isfinite(deadline):
                raise ValueError("deadline must be finite")
            self.deadline = deadline
        if self.threads > 1:
            try:
                with ThreadPoolExecutor(max_workers=self.threads) as executor:
                    self._executor = executor
                    return self._advance(iterations)
            finally:
                self._executor = None
        return self._advance(iterations)

    def _advance(self, iterations):
        stop = "iteration_budget"
        for _ in range(iterations):
            try:
                self._check()
                profile = {key: self._matching(table) for key, table in self._tables.items()}
                first, second = {}, {}
                own = self.kernel.valid.astype(np.float64)
                self._walk(self.root, 0, own, self.reach[1], profile, first)
                for key, (delta, _) in first.items():
                    table = self._tables[key]
                    profile[key] = self._matching(table, np.maximum(table.regrets + delta, 0.))
                self._walk(self.root, 1, own, self.reach[0], profile, second)
                self._check()
            except SearchBudgetExpired:
                stop = "deadline"
                break
            updates = {**first, **second}
            if set(updates) != set(self._tables):
                raise RuntimeError("An all-range sweep omitted an information-set table")
            if any(not np.isfinite(delta).all() or not np.isfinite(average).all()
                   for delta, average in updates.values()):
                stop = "nonfinite_update"
                break
            t = self.iterations + 1
            weight = max(0, t - self.average_delay)
            for key, (delta, average) in updates.items():
                table = self._tables[key]
                if not table.fixed:
                    np.maximum(table.regrets + delta, 0., out=table.regrets)
                if weight:
                    table.strategy_sum += weight * average
                    table.average_sweeps += 1
                table.sweeps += 1
            self.iterations = t
        self.last_stop = stop
        return self.diagnostics()

    def root_policy(self):
        return self._average(self.root.policy)

    def policy_at(self, context):
        """Return native IDs and copied averaged rows at a public decision."""
        node = self.nodes[context]
        return node.actions, self._average(node.policy)

    def policies(self):
        return {context: self.policy_at(context) for context, node in self.nodes.items()
                if node.average_sweeps}

    def continuation_at(self, boundary, player):
        if player not in (0, 1):
            raise ValueError("player must be zero or one")
        if not isinstance(boundary, Boundary):
            boundary = Boundary.from_state(boundary)
        return self._average(self.boundaries[boundary].choices[player])

    def continuation_policies(self):
        return {boundary: tuple(self._average(table) for table in node.choices)
                for boundary, node in self.boundaries.items()}

    def boundary_descriptors(self):
        return list(self.boundaries)

    def certificate(self, deadline=None):
        """Exact information-set best responses in the finite *learned* game.

        The hidden opponent continuation is integrated before maximizing, so a
        best response never observes it. Committed own policies remain fixed.
        The independent deadline neither consumes nor changes the solve clock.
        """
        if deadline is not None and not np.isfinite(deadline):
            raise ValueError("Certificate deadline must be finite")
        started = time.monotonic()

        def check():
            if deadline is not None and time.monotonic() >= deadline:
                raise SearchBudgetExpired()

        def walk(node, player, opponent, profile, best):
            check()
            if node.kind == "terminal":
                return self._terminal(node, player, opponent)
            if node.kind == "boundary":
                values = self._boundary_values(node, player, opponent, profile)
                sigma = profile[("continuation", node.boundary, player)]
                return values.max(axis=1) if best else (sigma * values).sum(axis=1)
            sigma = profile[node.context]
            if node.player == player:
                values = np.column_stack([walk(node.children[action], player, opponent, profile, best)
                                          for action in node.actions])
                return (values.max(axis=1) if best and not node.fixed
                        else (sigma * values).sum(axis=1))
            result = np.zeros(len(HANDS))
            for column, action in enumerate(node.actions):
                result += walk(node.children[action], player, opponent * sigma[:, column], profile, best)
            return result

        try:
            result = {}
            for label, profile in (
                    ("search", {key: self._average(table) for key, table in self._tables.items()}),
                    ("blueprint", {key: table.blueprint for key, table in self._tables.items()})):
                expected = float(self.reach[0] @ walk(self.root, 0, self.reach[1], profile, False)
                                 / self.joint_mass)
                best = [float(self.reach[p] @ walk(self.root, p, self.reach[1-p], profile, True)
                              / self.joint_mass) for p in (0, 1)]
                if not np.isfinite([expected, *best]).all() or sum(best) < -1e-8:
                    raise FloatingPointError("Invalid restricted learned-game certificate")
                result[f"{label}_expected_p0_bb"] = expected
                result[f"{label}_best_response_values_bb"] = best
                result[f"{label}_nash_conv_bb"] = max(0., float(sum(best)))
            check()
        except SearchBudgetExpired:
            return None
        result.update(status="complete", scope="full-range restricted learned continuation game",
                      compatible_joint_mass=self.joint_mass,
                      root_private_hands=int(self.kernel.valid.sum()),
                      nash_conv_change_bb=result["search_nash_conv_bb"]-result["blueprint_nash_conv_bb"],
                      elapsed_seconds=time.monotonic()-started)
        return result

    def diagnostics(self):
        valid = int(self.kernel.valid.sum())
        continuation_tables = [table for node in self.boundaries.values() for table in node.choices]
        return {"solver": "full_range_bilateral_portfolio_cfr_plus",
                "iterations": self.iterations, "root_sweeps": self.root.sweeps,
                "root_average_sweeps": self.root.average_sweeps,
                "root_private_hands": valid, "global_private_hand_rows": len(HANDS),
                "root_hand_updates": self.root.sweeps * valid,
                "all_hand_updates": sum(table.sweeps * valid for table in self._tables.values()),
                "decision_nodes": len(self.nodes), "tree_nodes": self.node_count,
                "boundaries": len(self.boundaries), "continuation_nodes": len(continuation_tables),
                "continuation_hand_updates": sum(table.sweeps * valid for table in continuation_tables),
                "continuation_min_sweeps": min((table.sweeps for table in continuation_tables), default=0),
                "continuation_coverage": 1. if continuation_tables and all(
                    table.sweeps == self.iterations for table in continuation_tables) and self.iterations else 0.,
                "table_bytes": self._table_bytes, "max_raises": self.max_raises,
                "average_delay": self.average_delay, "warm_start_weight": self.warm_start_weight,
                "warm_start_units": "conditional_bb_scaled_by_compatible_opponent_public_reach",
                "reused_policy_nodes": self.reused_policy_nodes,
                "leaf_values": "learned_low_rank_total_return_bb",
                "chance_boundary": "before_next_public_card",
                "threads": self.threads,
                "parallelism": "frozen-profile NumPy root-action subtrees",
                "private_hand_sampling": False, "stopped_reason": self.last_stop,
                "preparation_seconds": self.preparation_seconds,
                "elapsed_seconds": time.monotonic() - self.started}
