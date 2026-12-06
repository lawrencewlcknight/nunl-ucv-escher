"""Exact finite river games and two independently implemented CFR solvers.

Cards are private indices; public actions form a tree without chance or hidden
actions. A node's action columns follow ``children`` insertion order. Terminal
matrices contain player 0's utility in big blinds for every private pair. Joint
root probabilities, including card-blocker zeros, are fixed throughout a solve.

The vectorized reference uses ordinary signed cumulative regrets, simultaneous
updates, and own-reach-weighted averaging, initialized from the blueprint on its
first iteration. The sampled implementation adapts the same game to the generic
external-sampling solver. Neither solver trains or loads a neural model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time

import numpy as np

from .search_cfr import ExternalSamplingCFR, SearchBudgetExpired


@dataclass
class RiverNode:
    player: int
    children: dict[int, "RiverNode"] = field(default_factory=dict)
    payoff: np.ndarray | None = None
    blueprint: np.ndarray | None = None
    key: str = ""


@dataclass
class RiverGame:
    root: RiverNode
    joint: np.ndarray
    nodes: dict[str, RiverNode] = field(init=False, repr=False)

    def __post_init__(self):
        self.joint = np.array(self.joint, dtype=np.float64, copy=True)
        if (self.joint.ndim != 2 or not all(self.joint.shape)
                or not np.isfinite(self.joint).all() or (self.joint < 0).any()
                or not math.isclose(float(self.joint.sum()), 1.0, abs_tol=1e-10, rel_tol=0)):
            raise ValueError("joint must be a normalized nonnegative finite matrix")
        self.joint /= self.joint.sum()
        self.joint.flags.writeable = False
        self.nodes = {}
        seen = set()

        def visit(node):
            if id(node) in seen:
                raise ValueError("public nodes must form a tree, without shared nodes or cycles")
            seen.add(id(node))
            if node.player == -1:
                payoff = np.asarray(node.payoff, dtype=float)
                if node.children or payoff.shape != self.joint.shape or not np.isfinite(payoff).all():
                    raise ValueError("terminal payoff must match joint shape and have no children")
                node.payoff = payoff
                return
            if node.player not in (0, 1) or not node.children:
                raise ValueError("nonterminal node requires player 0 or 1 and children")
            if not isinstance(node.key, str) or not node.key or node.key in self.nodes:
                raise ValueError("nonterminal public keys must be nonempty and unique")
            if any(type(action) is not int for action in node.children):
                raise ValueError("actions must be integers")
            self.nodes[node.key] = node
            node.blueprint = _policy(node, node.blueprint, self.joint.shape)
            for child in node.children.values():
                visit(child)

        visit(self.root)


def _policy(node, probabilities, shape):
    probabilities = np.asarray(probabilities, dtype=float)
    if (probabilities.shape != (shape[node.player], len(node.children))
            or not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-10, rtol=0)):
        raise ValueError(f"invalid hand-by-action policy at {node.key!r}")
    return probabilities


def _policies(game, strategies):
    strategies = {} if strategies is None else strategies
    if set(strategies) - set(game.nodes):
        raise ValueError("strategy contains unknown public keys")
    return {key: _policy(node, strategies.get(key, node.blueprint), game.joint.shape)
            for key, node in game.nodes.items()}


def _mix(values, policy, player):
    result = np.zeros_like(values[0])
    for action, value in enumerate(values):
        probability = policy[:, action]
        result += value * (probability[:, None] if player == 0 else probability[None, :])
    return result


def evaluate(game: RiverGame, strategies: dict[str, np.ndarray] | None = None) -> float:
    """Expected player-0 big blinds; absent rows use their blueprint policy."""
    policies = _policies(game, strategies)

    def value(node):
        if node.player == -1:
            return node.payoff
        return _mix([value(child) for child in node.children.values()],
                    policies[node.key], node.player)

    return float(np.sum(game.joint * value(game.root)))


def best_response_values(game: RiverGame,
                         strategies: dict[str, np.ndarray] | None = None) -> tuple[float, float]:
    """Return each seat's own utility against the other's fixed policy.

    A best response chooses one action per own hand and public history after
    integrating over compatible opponent hands. Maximizing each payoff cell
    separately would be a clairvoyant response and is deliberately not used.
    """
    policies = _policies(game, strategies)
    result = []
    for player in (0, 1):
        def value(node, other_reach):
            if node.player == -1:
                return node.payoff if player == 0 else -node.payoff
            policy = policies[node.key]
            if node.player != player:
                children = [value(child, other_reach * policy[:, action])
                            for action, child in enumerate(node.children.values())]
                return _mix(children, policy, node.player)
            children = [value(child, other_reach) for child in node.children.values()]
            weight = game.joint * (other_reach[None, :] if player == 0 else other_reach[:, None])
            scores = np.stack([np.sum(weight * child, axis=1 - player) for child in children], axis=1)
            choices = scores.argmax(axis=1)
            selected = np.zeros_like(children[0])
            for action, child in enumerate(children):
                mask = choices == action
                selected += child * (mask[:, None] if player == 0 else mask[None, :])
            return selected

        result.append(float(np.sum(game.joint * value(game.root, np.ones(game.joint.shape[1 - player])))))
    return tuple(result)


def nash_conv(game: RiverGame, strategies: dict[str, np.ndarray] | None = None) -> float:
    """Sum of both unilateral improvement opportunities, in big blinds."""
    return float(sum(best_response_values(game, strategies)))


def _regret_policy(regrets):
    positive = np.maximum(regrets, 0)
    totals = positive.sum(axis=1, keepdims=True)
    return np.divide(positive, totals, out=np.full_like(positive, 1 / positive.shape[1]), where=totals > 0)


def _check_advance(iterations, deadline):
    if type(iterations) is not int or iterations < 0:
        raise ValueError("iterations must be a nonnegative integer")
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError("deadline must be an absolute finite monotonic time")


class FullTreeCFR:
    """Vectorized exhaustive reference; unfinished sweeps are never committed."""
    def __init__(self, game: RiverGame):
        self.game = game
        self.regrets = {key: np.zeros_like(node.blueprint) for key, node in game.nodes.items()}
        self.strategy_sum = {key: np.zeros_like(node.blueprint) for key, node in game.nodes.items()}
        self.iterations = 0
        self.elapsed_seconds = 0.0
        self.stopped_reason = "iteration_limit"

    def advance(self, iterations: int, deadline: float | None = None):
        _check_advance(iterations, deadline)
        started = time.monotonic()
        self.stopped_reason = "iteration_limit"

        def check():
            if deadline is not None and time.monotonic() >= deadline:
                raise SearchBudgetExpired()

        try:
            for _ in range(iterations):
                check()
                policies = {key: node.blueprint if self.iterations == 0 else _regret_policy(self.regrets[key])
                            for key, node in self.game.nodes.items()}
                regrets, averages = {}, {}

                def visit(node, reach0, reach1):
                    check()
                    if node.player == -1:
                        return node.payoff
                    policy = policies[node.key]
                    values = []
                    for action, child in enumerate(node.children.values()):
                        values.append(visit(child,
                            reach0 * policy[:, action] if node.player == 0 else reach0,
                            reach1 * policy[:, action] if node.player == 1 else reach1))
                    value = _mix(values, policy, node.player)
                    reach = reach0 if node.player == 0 else reach1
                    averages[node.key] = reach[:, None] * policy
                    if node.player == 0:
                        weights = self.game.joint * reach1[None, :]
                        regrets[node.key] = np.stack([np.sum(weights * (v - value), axis=1) for v in values], axis=1)
                    else:
                        weights = self.game.joint * reach0[:, None]
                        regrets[node.key] = np.stack([np.sum(weights * (value - v), axis=0) for v in values], axis=1)
                    return value

                visit(self.game.root, np.ones(self.game.joint.shape[0]), np.ones(self.game.joint.shape[1]))
                check()
                for key in regrets:
                    self.regrets[key] += regrets[key]
                    self.strategy_sum[key] += averages[key]
                self.iterations += 1
        except SearchBudgetExpired:
            self.stopped_reason = "time_limit"
        finally:
            self.elapsed_seconds += time.monotonic() - started
        return self.diagnostics()

    def policies(self):
        result = {}
        for key, node in self.game.nodes.items():
            totals = self.strategy_sum[key].sum(axis=1, keepdims=True)
            result[key] = np.divide(self.strategy_sum[key], totals,
                                   out=node.blueprint.copy(), where=totals > 0)
        return result

    def diagnostics(self):
        total = sum(self.game.joint.shape[node.player] for node in self.game.nodes.values())
        return {"iterations": self.iterations, "elapsed_seconds": self.elapsed_seconds,
                "stopped_reason": self.stopped_reason, "infosets_total": total,
                "infosets_with_regret": total if self.iterations else 0,
                "infosets_with_average": sum(int((row.sum(axis=1) > 0).sum()) for row in self.strategy_sum.values())}


class _SampledState:
    def __init__(self, node, hands):
        self.node, self.hands = node, hands

    def is_terminal(self): return self.node.player == -1
    def is_chance_node(self): return False
    def current_player(self): return self.node.player
    def legal_actions(self): return tuple(self.node.children)
    def information_state_string(self, player): return repr((self.node.key, player, self.hands[player]))
    def child(self, action): return _SampledState(self.node.children[action], self.hands)
    def returns(self):
        value = float(self.node.payoff[self.hands])
        return value, -value


class SampledCFR:
    """Root-pair sampling plus external sampling, with unit importance weights."""
    def __init__(self, game: RiverGame, seed: int = 0,
                 preserve_blueprint_until_regret_update: bool = False):
        self.game = game
        self.cdf = np.cumsum(game.joint.ravel())
        # Normalize the entire CDF so trailing blocker-zero cells stay zero
        # mass even when cumulative floating point error differs from sum().
        self.cdf /= self.cdf[-1]
        self.elapsed_seconds = 0.0
        self.stopped_reason = "iteration_limit"
        self.nodes_visited = self.terminal_evaluations = 0

        def sample(rng, traverser):
            index = int(np.searchsorted(self.cdf, rng.random(), side="right"))
            hands = tuple(int(i) for i in np.unravel_index(index, game.joint.shape))
            return _SampledState(game.root, hands), 1.0

        def default(state):
            row = state.node.blueprint[state.hands[state.node.player]]
            return dict(zip(state.node.children, row))

        self.solver = ExternalSamplingCFR(sample, seed=seed, default_policy=default,
            preserve_default_until_regret_update=preserve_blueprint_until_regret_update)

    @property
    def iterations(self):
        return self.solver.iterations

    def advance(self, iterations: int, deadline: float | None = None):
        _check_advance(iterations, deadline)
        stats = self.solver.solve(iterations, None if deadline is None else max(0, deadline - time.monotonic()))
        self.elapsed_seconds += stats.elapsed_seconds
        self.stopped_reason = stats.stopped_reason
        self.nodes_visited += stats.nodes_visited
        self.terminal_evaluations += stats.terminal_evaluations
        return self.diagnostics()

    def policies(self):
        result = {}
        for key, node in self.game.nodes.items():
            rows = []
            for hand, blueprint in enumerate(node.blueprint):
                policy = self.solver.strategy(repr((key, node.player, hand)), tuple(node.children),
                                              dict(zip(node.children, blueprint)))
                rows.append(list(policy.values()))
            result[key] = np.asarray(rows)
        return result

    def diagnostics(self):
        nodes = self.solver.nodes
        regrets, averages = [], []
        for key, node in self.game.nodes.items():
            for hand in range(self.game.joint.shape[node.player]):
                row = nodes.get(repr((key, node.player, hand)))
                regrets.append(0 if row is None else row.regret_updates)
                averages.append(0 if row is None else row.average_updates)
        return {"iterations": self.iterations, "elapsed_seconds": self.elapsed_seconds,
                "stopped_reason": self.stopped_reason, "nodes_visited": self.nodes_visited,
                "terminal_evaluations": self.terminal_evaluations, "infosets_total": len(regrets),
                "infosets_visited": len(nodes), "infosets_with_regret": int(np.count_nonzero(regrets)),
                "infosets_with_average": int(np.count_nonzero(averages)),
                "regret_updates_min": min(regrets, default=0),
                "regret_updates_median": float(np.median(regrets)) if regrets else 0.0,
                "regret_updates_max": max(regrets, default=0)}
