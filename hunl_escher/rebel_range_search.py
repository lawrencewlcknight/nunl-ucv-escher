"""Full-range linear CFR-D for belief-conditioned ReBeL subgames.

Every iteration freezes a complete two-seat profile, derives both realization
ranges at every public node, and evaluates the value network at every current
leaf PBS. The network returns conditional own-hand total returns in bb; exact
opponent blocker mass converts these to counterfactual values. Regrets are
signed and linearly weighted. There is no continuation portfolio or fixed
blueprint opponent in this solver.

Deployment retains one complete iteration by a weight-t reservoir, including
its public reaches. Its action likelihoods must be used for BOTH seats through
the whole subgame. The average policy is exported separately for training.
This implements CFR-D, not the paper's modified CFR-AVG algorithm. An optional
policy pseudoregret prior is explicitly not Appendix J's BR warm start.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import replace
import heapq
import time

import numpy as np

from .modicum import HANDS, HAND_ARRAY, public_context, rebuild_public
from .portfolio_range_search import BlockerKernel, PortfolioRangeSearch
from .range_search import HandKernel, RangeSearchLimit, _Node
from .rebel_belief import PBS, BeliefTarget, blocker_mass
from .search_cfr import SearchBudgetExpired


class _BeliefKernel(BlockerKernel):
    def compatible_mass(self, weights):
        # Integer support guards prevent cancellation from inventing a tiny
        # positive posterior for a completely blocked private holding.
        return blocker_mass(weights, self.board)


class BlueprintInitializer:
    """Batched frozen-blueprint initialization; never an opponent commitment.

    The exact v5 hand branches are cached once per board. Unknown encoders use
    the ordinary all-hand oracle. The initializer ignores PBS ranges because a
    blueprint is an information-state policy; learned PBS policies need not.
    """
    def __init__(self, game, oracle, *, cache_size=128):
        self.game, self.oracle = game, oracle
        self.cache_size = int(cache_size)
        if self.cache_size < 1:
            raise ValueError("cache_size must be positive")
        self._cache, self._boards = OrderedDict(), OrderedDict()
        self._neural_cache = None

    def _check(self):
        if hasattr(self.oracle, "check_budget"):
            self.oracle.check_budget()

    def _reserve(self, size):
        pass  # Bounded caches belong to the initializer, not the solver tables.

    def policy(self, pbs, actions):
        view = pbs.decision_view(HANDS[int(np.flatnonzero(
            ~np.isin(HAND_ARRAY, pbs.board_cards).any(axis=1))[0])])
        key = public_context(view)
        cached = self._cache.get(key)
        if cached is None:
            valid = ~np.isin(HAND_ARRAY, view.board_cards).any(axis=1)
            indices = np.flatnonzero(valid)
            self._neural_cache = self._boards.get(tuple(view.board_cards))
            rows = PortfolioRangeSearch._factored_blueprint(self, view, indices)
            if self._neural_cache is not None:
                self._boards[tuple(view.board_cards)] = self._neural_cache
                self._boards.move_to_end(tuple(view.board_cards))
                while len(self._boards) > 4:
                    self._boards.popitem(last=False)
            native = tuple(a for a in view.native_actions if a is not None)
            all_rows = np.zeros((len(HANDS), len(native)))
            if rows is not None:
                for column, action in enumerate(native):
                    all_rows[indices, column] = rows[:, view.native_actions.index(action)]
            else:
                for start in range(0, len(indices), 256):
                    self._check()
                    batch = indices[start:start+256]
                    predictions = self.oracle.many([replace(view, hole_cards=HANDS[i]) for i in batch])
                    for index, prediction in zip(batch, predictions):
                        for menu, probability in prediction.items():
                            action = view.native_actions[menu]
                            if action is not None:
                                all_rows[index, native.index(action)] += probability
            cached = native, all_rows
            self._cache[key] = cached
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(key)
        result = PortfolioRangeSearch._project(tuple(actions), *cached)
        masses = result.sum(axis=1)
        valid = ~np.isin(HAND_ARRAY, view.board_cards).any(axis=1)
        # An inserted off-menu action has zero blueprint mass. If a cap removes
        # all supported actions, a uniform local initializer remains legitimate:
        # it is an initialization only, never the executed fallback blueprint.
        result[valid & (masses == 0)] = 1. / len(actions)
        masses = result.sum(axis=1)
        result /= np.where(masses > 0, masses, 1.)[:, None]
        return result


class ReBeLRangeSearch:
    """One current betting round, 1,326 holdings per seat, dynamic leaf PBSs.

    ``value_evaluator.values(pbs)`` returns (2,H) conditional bb values. An
    optional ``many_values`` accepts a list of PBSs. ``policy_initializer`` is
    an object with ``policy(pbs, native_actions)`` or a callable of that shape;
    omission initializes uniformly. Every public state retained here has been
    reconstructed without either live private holding.
    """
    def __init__(self, game, public_state, reach, value_evaluator,
                 policy_initializer=None, *, seed=0, max_raises=2, max_nodes=4096,
                 deadline=None, required_actions=None, warm_start_weight=0.,
                 max_table_bytes=2 * 1024**3, threads=1, value_batch_size=8):
        for name, value, lower in (("max_raises", max_raises, 0), ("max_nodes", max_nodes, 1),
                                    ("max_table_bytes", max_table_bytes, 1),
                                    ("threads", threads, 1), ("value_batch_size", value_batch_size, 1)):
            if type(value) is not int or value < lower:
                raise ValueError(f"{name} must be an integer >= {lower}")
        if not np.isfinite(warm_start_weight) or warm_start_weight < 0:
            raise ValueError("warm_start_weight must be finite and nonnegative")
        if deadline is not None and not np.isfinite(deadline):
            raise ValueError("deadline must be finite")
        if public_state.is_terminal() or public_state.is_chance_node():
            raise ValueError("ReBeL search needs a live betting decision")
        view = public_state.decision_view()
        self.game, self.value_evaluator = game, value_evaluator
        self.policy_initializer = policy_initializer
        self.board, self.street = tuple(view.board_cards), view.street
        self.kernel = _BeliefKernel(self.board)
        self.showdown_kernel = HandKernel(self.board) if self.street == 3 else None
        self.max_raises, self.max_nodes, self.max_table_bytes = max_raises, max_nodes, max_table_bytes
        self.threads, self.value_batch_size = threads, value_batch_size
        self.deadline, self.warm_start_weight = deadline, float(warm_start_weight)
        self.rng = np.random.default_rng(seed)
        self.required_actions = {}
        for context, actions in ({} if required_actions is None else required_actions).items():
            actions = tuple(actions)
            if any(type(a) is not int or a < 0 for a in actions):
                raise ValueError("Required actions must be native nonnegative integers")
            self.required_actions[context] = tuple(sorted(set(actions)))
        # PBS masks board collisions, normalizes factors, and rejects impossible
        # root joint deals. Its public descriptor never stores private cards.
        self.pbs = PBS.from_state(public_state, reach)
        self.reach = self.pbs.ranges.copy()
        dummy = tuple(c for c in range(52) if c not in self.board)[:4]
        state = rebuild_public(game, view.public_history, self.board, (dummy[:2], dummy[2:]))
        self.nodes, self.leaves, self.public_nodes = {}, {}, {}
        self.node_count, self._table_bytes = 0, 0
        self.iterations, self.total_weight, self.sampled_iteration = 0, 0., None
        self._root_value_sum = np.zeros((2, len(HANDS)))
        self._sampled_profile, self._sampled_pbs, self._sampled_reaches = {}, {}, {}
        self._executor = None
        self.leaf_evaluations = self.belief_completions = 0
        self.last_stop, self.started = "not_started", time.monotonic()
        self.root = self._build(state, self.reach.copy(), raises=0)
        self.actions, self.root_context = self.root.actions, self.root.context
        self.preparation_seconds = time.monotonic() - self.started

    def _check(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise SearchBudgetExpired()

    def close(self):
        """The executor is scoped to advance; keep cleanup API composable."""
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None

    def _reserve(self, size):
        if self._table_bytes + size > self.max_table_bytes:
            raise RangeSearchLimit("ReBeL strategy/snapshot tables exceed max_table_bytes")
        self._table_bytes += size

    def _pbs(self, state, reaches):
        """Define neural counterfactual inputs even on zero-probability paths.

        Only the network input is completed, never the original realization
        reach used in CFR or deployment. A zero seat factor uses its root prior;
        if the resulting factors remain mutually incompatible, both root priors
        are used. These paths cannot be selected by on-policy sampled play.
        """
        factors = np.asarray(reaches, dtype=np.float64).copy()
        completed = False
        for player in (0, 1):
            if factors[player].sum() <= 0:
                factors[player] = self.reach[player]
                completed = True
        mass = factors[0] @ self.kernel.compatible_mass(factors[1])
        if mass <= 0:
            factors[:] = self.reach
            completed = True
        return PBS.from_state(state, factors), completed

    def _default(self, pbs, actions):
        if self.policy_initializer is None:
            rows = np.full((len(HANDS), len(actions)), 1. / len(actions))
        else:
            function = getattr(self.policy_initializer, "policy", self.policy_initializer)
            rows = np.asarray(function(pbs, actions), dtype=np.float64).copy()
        if (rows.shape != (len(HANDS), len(actions)) or not np.isfinite(rows).all()
                or (rows < 0).any()):
            raise ValueError("A policy initializer must return finite nonnegative HxA rows")
        mass = rows.sum(axis=1)
        if (mass[self.kernel.valid] <= 0).any():
            raise ValueError("A policy initializer returned an empty valid hand row")
        rows /= np.where(mass > 0, mass, 1.)[:, None]
        rows[~self.kernel.valid] = 0.
        return rows

    def _build(self, state, reaches, raises, folder=None):
        self._check()
        if self.node_count >= self.max_nodes:
            raise RangeSearchLimit(f"ReBeL tree exceeds max_nodes={self.max_nodes}")
        self.node_count += 1
        board, history = tuple(state._cards[4:]), tuple(state._public_history)
        context = (state.current_player(), board, history)
        # Persistent snapshot copies and normalized PBS factors, plus transient
        # realization vectors. This is a bounded numeric-table accounting limit.
        self._reserve(8 * 2 * len(HANDS) * 6)
        if state.is_terminal():
            if folder is None and len(board) != 5:
                raise RangeSearchLimit("Showdown needs a complete public board")
            node = _Node("terminal", state, board, context=context, folder=folder,
                         spent=state._spent(), history=history)
            self.public_nodes[context] = node
            return node
        if state.is_chance_node():
            if board != self.board or self.street == 3:
                raise RangeSearchLimit("A ReBeL leaf must precede the next public card")
            node = _Node("leaf", state, board, context=context, history=history)
            self.leaves[context] = self.public_nodes[context] = node
            return node
        view = state.decision_view()
        if view.street != self.street:
            raise RangeSearchLimit("ReBeL tree crossed its public chance boundary")
        context = public_context(view)
        required = set(self.required_actions.get(context, ()))
        fold, call, minimum, maximum = state._bounds()
        def legal(action):
            return ((action == 0 and fold) or (action == 1 and call)
                    or (action >= 2 and minimum is not None and minimum <= action <= maximum))
        if any(not legal(a) for a in required):
            raise RangeSearchLimit("A required native action is illegal at its public context")
        candidates = {a for a in view.native_actions if a is not None} | required
        actions = tuple(sorted(a for a in candidates
                       if legal(a) and (a < 2 or raises < self.max_raises or a in required)))
        if not actions:
            raise RangeSearchLimit("A native decision has no actions")
        pbs, _ = self._pbs(state, reaches)
        default = self._default(pbs, actions)
        self._reserve(default.nbytes * 6)
        mass = self.kernel.compatible_mass(reaches[1-view.actor])
        node = _Node("decision", state, board, player=view.actor, actions=actions,
                     context=context, history=history, default=default,
                     regrets=self.warm_start_weight * default * mass[:, None],
                     strategy_sum=np.zeros_like(default))
        self.nodes[context] = self.public_nodes[context] = node
        for column, action in enumerate(actions):
            child = state.clone()
            child.apply_native_action(action)
            child_reaches = reaches.copy()
            child_reaches[node.player] *= default[:, column]
            node.children[action] = self._build(child, child_reaches, raises + (action >= 2),
                                               view.actor if action == 0 else None)
        return node

    @staticmethod
    def _matching(node):
        positive = np.maximum(node.regrets, 0.)
        mass = positive.sum(axis=1)
        return np.divide(positive, mass[:, None], out=node.default.copy(), where=mass[:, None] > 0)

    @staticmethod
    def _average(node):
        mass = node.strategy_sum.sum(axis=1)
        return np.divide(node.strategy_sum, mass[:, None], out=node.default.copy(), where=mass[:, None] > 0)

    def _propagate(self, profile):
        reaches, behaviours, beliefs, completed = {}, {}, {}, set()
        def visit(node, behaviour):
            self._check()
            path = self.reach * behaviour
            reaches[node.context], behaviours[node.context] = path, behaviour
            if node.kind != "terminal":
                beliefs[node.context], used = self._pbs(node.state, path)
                if used:
                    completed.add(node.context)
            if node.kind == "decision":
                for column, action in enumerate(node.actions):
                    child_behaviour = behaviour.copy()
                    child_behaviour[node.player] *= profile[node.context][:, column]
                    visit(node.children[action], child_behaviour)
        visit(self.root, np.tile(self.kernel.valid, (2, 1)).astype(np.float64))
        return reaches, behaviours, beliefs, completed

    def _leaf_values(self, beliefs):
        keys, result = list(self.leaves), {}
        for start in range(0, len(keys), self.value_batch_size):
            self._check()
            batch = keys[start:start+self.value_batch_size]
            pbs = [beliefs[key] for key in batch]
            if hasattr(self.value_evaluator, "many_values"):
                values = np.asarray(self.value_evaluator.many_values(pbs), dtype=np.float64)
            else:
                values = np.asarray([self.value_evaluator.values(b) for b in pbs], dtype=np.float64)
            if values.shape != (len(batch), 2, len(HANDS)):
                raise ValueError("Value evaluator must return one (2,1326) array per PBS")
            if not np.isfinite(values).all():
                raise FloatingPointError("Nonfinite belief leaf values")
            values = values * self.kernel.valid
            result.update(zip(batch, values))
            self._check()
        return result

    def _terminal_values(self, node, reaches):
        values = np.empty((2, len(HANDS)))
        for player in (0, 1):
            if node.folder is not None:
                payoff = (-node.spent[player] if node.folder == player else node.spent[1-player]) / 100.
                values[player] = payoff * self.kernel.compatible_mass(reaches[1-player])
            else:
                values[player] = self.showdown_kernel.showdown(reaches[1-player], player=player,
                                                               spent=node.spent)
        return values

    def _walk(self, node, profile, reaches, behaviours, leaves, pending):
        self._check()
        path = reaches[node.context]
        if node.kind == "terminal":
            return self._terminal_values(node, path)
        if node.kind == "leaf":
            return leaves[node.context] * np.asarray([
                self.kernel.compatible_mass(path[1-player]) for player in (0, 1)])
        if node is self.root and self._executor is not None and len(node.actions) > 1:
            def child_walk(action):
                updates = {}
                value = self._walk(node.children[action], profile, reaches, behaviours, leaves, updates)
                return value, updates
            results = list(self._executor.map(child_walk, node.actions))
            children = [result for result, _ in results]
            for _, updates in results:
                pending.update(updates)
        else:
            children = [self._walk(node.children[action], profile, reaches, behaviours, leaves, pending)
                        for action in node.actions]
        values = np.stack(children, axis=2)  # seat, hand, action
        sigma, player = profile[node.context], node.player
        result = values.sum(axis=2)
        result[player] = (values[player] * sigma).sum(axis=1)
        pending[node.context] = (values[player] - result[player, :, None],
                                 behaviours[node.context][player, :, None] * sigma)
        return result

    def _conditional(self, counterfactual, reaches):
        mass = np.asarray([self.kernel.compatible_mass(reaches[1-player]) for player in (0, 1)])
        return np.divide(counterfactual, mass, out=np.zeros_like(counterfactual), where=mass > 0)

    def advance(self, iterations, deadline=None):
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
        self.last_stop = "iteration_budget"
        for _ in range(iterations):
            rng_state = copy.deepcopy(self.rng.bit_generator.state)
            try:
                self._check()
                profile = {key: self._matching(node) for key, node in self.nodes.items()}
                reaches, behaviours, beliefs, completed = self._propagate(profile)
                leaves = self._leaf_values(beliefs)
                pending = {}
                values = self._walk(self.root, profile, reaches, behaviours, leaves, pending)
                values = self._conditional(values, self.reach)
                if set(pending) != set(self.nodes):
                    raise RuntimeError("A complete CFR-D iteration omitted a public information set")
                if (not np.isfinite(values).all() or any(not np.isfinite(a).all() for pair in pending.values()
                                                       for a in pair)):
                    raise FloatingPointError("Nonfinite CFR-D iteration")
                t = self.iterations + 1
                replacement = self.rng.random() < t / (self.total_weight + t)
                self._check()
            except (SearchBudgetExpired, FloatingPointError) as exc:
                self.rng.bit_generator.state = rng_state
                self.last_stop = "deadline" if isinstance(exc, SearchBudgetExpired) else "nonfinite_update"
                break
            # Everything above is disposable. No regrets, averages, sample,
            # targets, RNG progression or coverage commit on an aborted sweep.
            for key, (delta, average) in pending.items():
                node = self.nodes[key]
                node.regrets += t * delta
                node.strategy_sum += t * average
                node.sweeps += 1
                node.average_sweeps += 1
            self._root_value_sum += t * values
            self.total_weight += t
            self.iterations = t
            self.leaf_evaluations += len(leaves)
            self.belief_completions += len(completed)
            if replacement:
                self._sampled_profile = profile
                self._sampled_pbs = beliefs
                self._sampled_reaches = reaches
                self.sampled_iteration = t
        return self.diagnostics()

    @property
    def sampled_profile(self):
        """A copy of one complete iteration, common to both seats."""
        return {key: rows.copy() for key, rows in self._sampled_profile.items()}

    @property
    def sampled_reaches(self):
        return {key: ranges.copy() for key, ranges in self._sampled_reaches.items()}

    def policies(self, sampled=True):
        if sampled and not self.iterations:
            raise ValueError("No complete iteration is available for deployment")
        return {key: (node.actions, self._sampled_profile[key].copy() if sampled else self._average(node))
                for key, node in self.nodes.items()}

    def policy_at(self, context, sampled=True):
        node = self.nodes[context]
        if sampled and not self.iterations:
            raise ValueError("No complete iteration is available for deployment")
        return node.actions, self._sampled_profile[context].copy() if sampled else self._average(node)

    def root_policy(self, sampled=True):
        return self.policy_at(self.root_context, sampled=sampled)[1]

    def root_values(self):
        if not self.iterations:
            raise ValueError("Root targets require a complete CFR-D iteration")
        return self._root_value_sum / self.total_weight

    def node_pbs(self, sampled=True, deadline=None):
        if sampled:
            if not self.iterations:
                raise ValueError("No complete iteration is available for PBS snapshots")
            return dict(self._sampled_pbs)
        profile = {key: self._average(node) for key, node in self.nodes.items()}
        previous_deadline = self.deadline
        self.deadline = deadline
        try:
            return self._propagate(profile)[2]
        finally:
            self.deadline = previous_deadline

    def node_examples(self, deadline=None):
        """Average-policy labels at PBSs induced by that average profile.

        These are training labels only. Their likelihoods never substitute for
        the sampled complete iteration's deployment belief update.
        """
        profile = {key: self._average(node) for key, node in self.nodes.items()}
        previous_deadline = self.deadline
        self.deadline = deadline
        try:
            _, _, beliefs, completed = self._propagate(profile)
        finally:
            self.deadline = previous_deadline
        return [(beliefs[key], node.actions, profile[key]) for key, node in self.nodes.items()
                if key not in completed]

    def training_examples(self, deadline=None):
        examples = []
        for pbs, actions, policy in self.node_examples(deadline=deadline):
            context = (pbs.actor, pbs.board_cards, pbs.public_history)
            examples.append(BeliefTarget(pbs, self.root_values() if context == self.root_context else None,
                                         policy_actions=actions, policy=policy))
        return examples

    def diagnostics(self):
        valid = int(self.kernel.valid.sum())
        return {"solver": "full_range_linear_cfr_d", "iterations": self.iterations,
                "root_private_hands": valid, "global_private_hand_rows": len(HANDS),
                "root_hand_updates": self.iterations * valid * 2,
                "all_hand_updates": sum(node.sweeps * valid for node in self.nodes.values()),
                "decision_nodes": len(self.nodes), "tree_nodes": self.node_count,
                "leaf_nodes": len(self.leaves), "leaf_evaluations": self.leaf_evaluations,
                "leaf_beliefs": "both_seats_current_iteration_realization_ranges",
                "leaf_boundary": "before_next_public_card", "regrets": "signed_linear",
                "deployment": "one_weight_t_sampled_complete_iteration",
                "sampled_iteration": self.sampled_iteration, "total_iteration_weight": self.total_weight,
                "belief_completions": self.belief_completions,
                "value_target": "weight_t_average_current_iteration_conditional_root_values_bb",
                "warm_start": "none" if not self.warm_start_weight else "conditional_bb_policy_pseudoregret",
                "warm_start_weight": self.warm_start_weight, "table_bytes": self._table_bytes,
                "threads": self.threads, "private_hand_sampling": False,
                "stopped_reason": self.last_stop, "preparation_seconds": self.preparation_seconds,
                "elapsed_seconds": time.monotonic()-self.started}


def terminal_teacher_values(solver, *, deadline=None, cards=None):
    """Export full-range conditional values of a persistent terminal profile.

    River export is exact for the saved average profile. Turn export defaults
    to all 48 public river proposals and exact 1/44 private-compatible chance
    weighting, including blockers. ``cards`` optionally supplies uniform public
    proposals (with replacement allowed) for an unbiased sampling estimate.
    This evaluates the teacher's average profile; it is not a CFR-D value
    target and does not certify that the teacher is an equilibrium.

    A deadline/structural failure raises rather than returning partial targets.
    Previously unvisited public-card trees may be cached, but solver regrets,
    averages, RNG and completed-iteration counters are unchanged.
    """
    if solver.street not in (2, 3):
        raise ValueError("A terminal teacher must have a turn or river root")
    if deadline is not None and not np.isfinite(deadline):
        raise ValueError("deadline must be finite")
    if solver.street == 3:
        if cards is not None:
            raise ValueError("River teachers do not take chance proposals")
        proposals = (None,)
    else:
        proposals = tuple(solver.board_counts) if cards is None else tuple(cards)
        if not proposals or any(type(card) is not int or card not in solver.board_counts for card in proposals):
            raise ValueError("Turn proposals must be public-compatible river cards")
    previous_deadline = solver.deadline
    oracle = getattr(solver, "oracle", None)
    oracle_deadline = getattr(oracle, "deadline", None)
    solver.deadline = deadline
    if oracle is not None and hasattr(oracle, "deadline"):
        oracle.deadline = deadline
    try:
        total = np.zeros((2, len(HANDS)))
        for card in proposals:
            solver._check()
            packed = solver._pack(card)
            profile = {node.context: solver._average(node) for node, _ in packed["slots"]}
            for player in (0, 1):
                total[player] += solver._compiled_walk(packed, player, profile, deadline=deadline)[0]
        total /= len(proposals)
        mass = np.asarray([blocker_mass(solver.reach[1-player], solver.board)
                           for player in (0, 1)])
        result = np.divide(total, mass, out=np.zeros_like(total), where=mass > 0)
        solver._check()
        if not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite terminal teacher target")
        return result
    finally:
        solver.deadline = previous_deadline
        if oracle is not None and hasattr(oracle, "deadline"):
            oracle.deadline = oracle_deadline


persistent_teacher_values = terminal_teacher_values


def persistent_teacher_examples(solver, *, limit=16, deadline=None):
    """Export concentrated descendant PBSs and teacher average-policy labels.

    Traverse the cached public tree in deterministic depth-first order. Both
    seats' action likelihoods and every observed public-card mask condition the
    ranges. Impossible joint paths are omitted, never completed. Ranking uses
    the mean squared mass of the two normalized range factors; ties use the
    public board, history and actor. Only ``limit`` candidate range copies are
    retained, so memory does not grow with the number of river trees.

    This does not build missing chance children: call the exact value export
    first when labels from all 48 river proposals are required. The root is
    excluded because its value/policy target is exported separately. A budget
    failure raises without returning a partial set of labels.
    """
    if type(limit) is not int or limit < 0:
        raise ValueError("limit must be a nonnegative integer")
    if deadline is not None and not np.isfinite(deadline):
        raise ValueError("deadline must be finite")
    if solver.street not in (2, 3):
        raise ValueError("A terminal teacher must have a turn or river root")
    if limit == 0:
        return []

    def check():
        if deadline is not None and time.monotonic() >= deadline:
            raise SearchBudgetExpired()

    candidates, masks = [], {}
    visited = 0

    def visit(node, reaches):
        nonlocal visited
        check()
        visited += 1
        if visited > solver.max_nodes:
            raise RangeSearchLimit("Teacher example traversal exceeds max_nodes")
        if node.kind == "terminal":
            return
        board = tuple(node.board)
        if board not in masks:
            masks[board] = ~np.isin(HAND_ARRAY, board).any(axis=1)
        ranges = reaches * masks[board]
        masses = ranges.sum(axis=1)
        if (masses <= 0).any():
            return
        ranges /= masses[:, None]
        if ranges[0] @ blocker_mass(ranges[1], board) <= 0:
            return
        if node.kind == "chance":
            for card in sorted(node.children):
                visit(node.children[card], ranges)
            return
        if node.kind != "decision":
            raise ValueError("Unknown persistent teacher node type")
        policy = solver._average(node)
        if node is not solver.root:
            score = float(np.square(ranges).sum() / 2.)
            key = (board, tuple(node.history), int(node.player))
            entry = (score, key, node, ranges)
            if len(candidates) < limit:
                heapq.heappush(candidates, entry)
            elif (score, key) > candidates[0][:2]:
                heapq.heapreplace(candidates, entry)
        for column, action in enumerate(node.actions):
            child_ranges = ranges.copy()
            child_ranges[node.player] *= policy[:, column]
            visit(node.children[action], child_ranges)

    visit(solver.root, np.asarray(solver.reach, dtype=np.float64))
    result = []
    for _, _, node, ranges in sorted(candidates, key=lambda entry: entry[:2], reverse=True):
        check()
        pbs = PBS.from_state(node.state, ranges)
        result.append(BeliefTarget(pbs, policy_actions=node.actions,
                                  policy=solver._average(node)))
    check()
    return result
