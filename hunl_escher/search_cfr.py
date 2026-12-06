"""Tabular, two-player external-sampling MCCFR for a finite search game.

The adapter supplies a sequential, perfect-recall, zero-sum game using the
small OpenSpiel-style ``SearchState`` interface below. It also supplies root
samples and their *target mass / proposal probability* importance weights.
The proposal must cover every positive-mass root, and the target distribution
must remain fixed during a solve. These properties cannot be inferred from a
sample, so they are the adapter's responsibility.

Every traverser action is expanded. Chance uses its actual distribution. The
other player's actions use its strategy or an optional full-support proposal,
corrected by target/proposal likelihood ratios. Ordinary cumulative regrets
are used (no clipping of sampled cumulative regrets). For two players, accumulating the
other player's strategy on its sampled visits estimates its own-reach-weighted
average, up to a fixed information-set chance mass. Multiplying those updates
by the root and preceding action importance weights preserves that cancellation.
Multiplying them by own reach *again* would incorrectly square that reach. This is the standard
two-player ``SIMPLE`` average in OpenSpiel's external_sampling_mccfr module.

Both traversals use the iteration's frozen strategy, and updates are committed
only after both finish. Deadlines are cooperative: a slow adapter call cannot
be preempted, but its unfinished iteration is never committed. Approximate
leaf utilities, information abstraction and depth cuts belong in the adapter;
this module does not silently truncate branches or expose sampled hidden state
to the information-set key.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
import time
from typing import Callable, Mapping, Protocol, Sequence


class SearchState(Protocol):
    def is_terminal(self) -> bool: ...
    def returns(self) -> Sequence[float]: ...
    def is_chance_node(self) -> bool: ...
    def chance_outcomes(self) -> Sequence[tuple[int, float]]: ...
    def current_player(self) -> int: ...
    def legal_actions(self) -> Sequence[int]: ...
    def information_state_string(self, player: int) -> str: ...
    def child(self, action: int) -> SearchState: ...


RootSampler = Callable[[random.Random, int], tuple[SearchState, float]]
DefaultPolicy = Callable[[SearchState], Mapping[int, float]]
ProposalPolicy = Callable[[SearchState, Mapping[int, float]], Mapping[int, float]]


class SearchBudgetExpired(Exception):
    """An adapter may also raise this to abort an entire unfinished iteration."""


class _NodeLimitReached(Exception):
    pass


@dataclass(frozen=True)
class InformationSetStats:
    player: int
    legal_actions: tuple[int, ...]
    regrets: tuple[float, ...]
    strategy_sum: tuple[float, ...]
    regret_updates: int
    average_updates: int


@dataclass(frozen=True)
class SearchSolveStats:
    iterations_completed: int
    total_iterations: int
    nodes_visited: int
    terminal_evaluations: int
    chance_samples: int
    infosets: int
    elapsed_seconds: float
    stopped_reason: str


@dataclass
class _Node:
    player: int
    actions: tuple[int, ...]
    regrets: list[float]
    strategy_sum: list[float]
    regret_updates: int = 0
    average_updates: int = 0
    initial_policy: tuple[float, ...] | None = None


@dataclass
class _Pending:
    player: int
    actions: tuple[int, ...]
    policy: tuple[float, ...]
    regrets: list[float] = field(default_factory=list)
    strategy_sum: list[float] = field(default_factory=list)
    regret_updates: int = 0
    average_updates: int = 0


def _actions(actions: Sequence[int]) -> tuple[int, ...]:
    result = tuple(actions)
    if not result or len(set(result)) != len(result):
        raise ValueError("legal actions must be nonempty and unique")
    return result


def _distribution(actions: tuple[int, ...], probabilities: Mapping[int, float]) -> tuple[float, ...]:
    if set(probabilities) - set(actions):
        raise ValueError("policy contains illegal actions")
    values = tuple(float(probabilities.get(action, 0.0)) for action in actions)
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("policy probabilities must be finite and nonnegative")
    total = math.fsum(values)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("policy probabilities must have positive finite mass")
    return tuple(value / total for value in values)


def _regret_matching(regrets: Sequence[float]) -> tuple[float, ...]:
    positive = tuple(max(0.0, regret) for regret in regrets)
    total = math.fsum(positive)
    if total > 0:
        return tuple(value / total for value in positive)
    return (1.0 / len(positive),) * len(positive)


def _sample_index(rng: random.Random, probabilities: Sequence[float]) -> int:
    threshold = rng.random()
    cumulative = 0.0
    last_positive = 0
    for index, probability in enumerate(probabilities):
        if probability > 0:
            last_positive = index
        cumulative += probability
        if threshold < cumulative:
            return index
    # Floating point summation can leave a tiny gap below one. Never select a
    # final zero-probability action to fill that gap.
    return last_positive


class ExternalSamplingCFR:
    """A reusable solver; ``solve`` may resume from completed iterations.

    ``default_policy`` initializes only previously unseen information sets.
    Subsequently, no positive regret means uniform play, as in ordinary CFR.
    ``strategy(..., default=...)`` separately provides the caller's fallback
    when an information set has accumulated no average-policy mass.
    Opting into ``preserve_default_until_regret_update`` retains the initial
    default after average-only visits until the first committed regret update.
    The historical initialization behavior remains the default.

    ``proposal_policy(state, target_policy)`` optionally changes only how the
    non-traverser's action is sampled. Its normalized probabilities must cover
    every action with positive target probability. Descendant updates and the
    utility estimate returned to ancestors receive target/proposal corrections;
    the current node's average uses the target policy and incoming weight. A
    sampled action of zero target probability has zero contribution and is not
    traversed. The target game and learned strategy remain unchanged.

    Optional discounting scales old regrets by sqrt(t)/sqrt(t+1), for t starting
    at one, before adding iteration t's regrets. Averaging may start after a
    configured warmup. Both are disabled by default. Discounting is global,
    including information sets not sampled in that iteration.
    """

    def __init__(
        self,
        root_sampler: RootSampler,
        *,
        seed: int = 0,
        default_policy: DefaultPolicy | None = None,
        proposal_policy: ProposalPolicy | None = None,
        preserve_default_until_regret_update: bool = False,
        regret_discount_iterations: int = 0,
        average_warmup_iterations: int = 0,
        max_nodes_per_iteration: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if type(preserve_default_until_regret_update) is not bool:
            raise ValueError("preserve_default_until_regret_update must be boolean")
        for name, value in (("regret_discount_iterations", regret_discount_iterations),
                            ("average_warmup_iterations", average_warmup_iterations)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if max_nodes_per_iteration is not None and (
            not isinstance(max_nodes_per_iteration, int)
            or isinstance(max_nodes_per_iteration, bool)
            or max_nodes_per_iteration <= 0
        ):
            raise ValueError("max_nodes_per_iteration must be a positive integer")
        self.root_sampler = root_sampler
        self.rng = random.Random(seed)
        self.default_policy = default_policy
        self.preserve_default_until_regret_update = preserve_default_until_regret_update
        self.proposal_policy = proposal_policy
        self.regret_discount_iterations = regret_discount_iterations
        self.average_warmup_iterations = average_warmup_iterations
        self.max_nodes_per_iteration = max_nodes_per_iteration
        self._clock = clock
        self._nodes: dict[str, _Node] = {}
        self.iterations = 0
        self.deadline: float | None = None
        self._nodes_visited = 0
        self._terminal_evaluations = 0
        self._chance_samples = 0
        self._iteration_nodes = 0

    @property
    def nodes(self) -> dict[str, InformationSetStats]:
        """A read-only-by-copy snapshot of committed information-set statistics."""
        return {
            key: InformationSetStats(node.player, node.actions, tuple(node.regrets),
                                     tuple(node.strategy_sum), node.regret_updates,
                                     node.average_updates)
            for key, node in self._nodes.items()
        }

    def strategy(
        self, information_key: str, legal_actions: Sequence[int],
        default: Mapping[int, float] | None = None,
    ) -> dict[int, float]:
        """Return the average policy; use ``default`` if no average was learned."""
        actions = _actions(legal_actions)
        node = self._nodes.get(information_key)
        if node is not None:
            self._validate_actions(node.actions, actions)
        if node is not None and math.fsum(node.strategy_sum) > 0:
            probabilities = _distribution(actions, dict(zip(actions, node.strategy_sum)))
        elif default is not None:
            probabilities = _distribution(actions, default)
        else:
            probabilities = (1.0 / len(actions),) * len(actions)
        return dict(zip(actions, probabilities))

    def current_strategy(self, information_key: str, legal_actions: Sequence[int]) -> dict[int, float]:
        actions = _actions(legal_actions)
        node = self._nodes.get(information_key)
        if node is not None:
            self._validate_actions(node.actions, actions)
        if (node is not None and self.preserve_default_until_regret_update
                and node.regret_updates == 0 and node.initial_policy is not None):
            probabilities = node.initial_policy
        else:
            probabilities = (_regret_matching(node.regrets) if node is not None
                             else (1.0 / len(actions),) * len(actions))
        return dict(zip(actions, probabilities))

    @staticmethod
    def _validate_actions(expected: tuple[int, ...], actual: tuple[int, ...]) -> None:
        if expected != actual:
            raise ValueError("an information set must have identical ordered legal actions")

    def _check_deadline(self) -> None:
        if self.deadline is not None and self._clock() >= self.deadline:
            raise SearchBudgetExpired("search deadline reached")

    def _lookup(self, state: SearchState, pending: dict[str, _Pending]) -> _Pending:
        player = state.current_player()
        if player not in (0, 1):
            raise ValueError("search requires a sequential two-player game")
        actions = _actions(state.legal_actions())
        key = state.information_state_string(player)
        if not isinstance(key, str):
            raise ValueError("information-set keys must be strings")
        existing = pending.get(key)
        committed = self._nodes.get(key)
        for entry in (existing, committed):
            if entry is not None:
                if entry.player != player:
                    raise ValueError("information-set keys must distinguish players")
                self._validate_actions(entry.actions, actions)
        if existing is not None:
            return existing
        if committed is not None:
            if (self.preserve_default_until_regret_update
                    and committed.regret_updates == 0 and committed.initial_policy is not None):
                policy = committed.initial_policy
            else:
                policy = _regret_matching(committed.regrets)
        elif self.default_policy is not None:
            policy = _distribution(actions, self.default_policy(state))
        else:
            policy = (1.0 / len(actions),) * len(actions)
        entry = _Pending(player, actions, policy, [0.0] * len(actions), [0.0] * len(actions))
        pending[key] = entry
        return entry

    def _traverse(
        self, state: SearchState, traverser: int, update_weight: float,
        pending: dict[str, _Pending], average: bool,
    ) -> float:
        self._check_deadline()
        self._nodes_visited += 1
        self._iteration_nodes += 1
        if self.max_nodes_per_iteration is not None and self._iteration_nodes > self.max_nodes_per_iteration:
            raise _NodeLimitReached
        if state.is_terminal():
            values = tuple(float(value) for value in state.returns())
            self._check_deadline()
            if len(values) != 2 or any(not math.isfinite(value) for value in values):
                raise ValueError("terminal returns must be two finite utilities")
            if not math.isclose(values[0] + values[1], 0.0, abs_tol=1e-8, rel_tol=0.0):
                raise ValueError("search requires zero-sum terminal returns")
            self._terminal_evaluations += 1
            return values[traverser]
        if state.is_chance_node():
            outcomes = tuple(state.chance_outcomes())
            if not outcomes:
                raise ValueError("chance outcomes must be nonempty")
            actions, probabilities = zip(*outcomes)
            if len(set(actions)) != len(actions) or set(actions) != set(state.legal_actions()):
                raise ValueError("chance outcomes must cover unique legal actions")
            probabilities = tuple(float(value) for value in probabilities)
            if (any(not math.isfinite(value) or value < 0 for value in probabilities)
                    or not math.isclose(math.fsum(probabilities), 1.0, rel_tol=0.0, abs_tol=1e-10)):
                raise ValueError("chance probabilities must be finite, nonnegative and sum to one")
            self._chance_samples += 1
            action = actions[_sample_index(self.rng, probabilities)]
            return self._traverse(state.child(action), traverser, update_weight, pending, average)
        entry = self._lookup(state, pending)
        if entry.player != traverser:
            if average:
                for index, probability in enumerate(entry.policy):
                    entry.strategy_sum[index] += update_weight * probability
                entry.average_updates += 1
            proposal = entry.policy
            if self.proposal_policy is not None:
                proposal = _distribution(entry.actions, self.proposal_policy(
                    state, dict(zip(entry.actions, entry.policy))))
                if any(target > 0 and sampled <= 0 for target, sampled in zip(entry.policy, proposal)):
                    raise ValueError("action proposal must support every positive target probability")
            index = _sample_index(self.rng, proposal)
            if entry.policy[index] == 0:
                return 0.0
            ratio = entry.policy[index] / proposal[index]
            child_weight = update_weight * ratio
            if not math.isfinite(ratio) or not math.isfinite(child_weight):
                raise ValueError("nonfinite action importance weight; increase proposal support")
            # The incoming ratio corrects descendant counterfactual/average
            # updates; returning the ratio separately corrects ancestor values.
            return ratio * self._traverse(state.child(entry.actions[index]), traverser,
                                          child_weight, pending, average)
        values = [self._traverse(state.child(action), traverser, update_weight, pending, average)
                  for action in entry.actions]
        value = math.fsum(probability * utility for probability, utility in zip(entry.policy, values))
        for index, utility in enumerate(values):
            entry.regrets[index] += update_weight * (utility - value)
        entry.regret_updates += 1
        return value

    def _commit(self, pending: dict[str, _Pending]) -> None:
        iteration = self.iterations + 1
        discount = (math.sqrt(iteration / (iteration + 1))
                    if iteration <= self.regret_discount_iterations else 1.0)
        # Validate before changing any persistent state. Importance weights may
        # be finite yet large enough to overflow when multiplied by utilities.
        for key, entry in pending.items():
            old = self._nodes.get(key)
            regrets = [discount * (old.regrets[i] if old else 0.0) + delta
                       for i, delta in enumerate(entry.regrets)]
            averages = [(old.strategy_sum[i] if old else 0.0) + delta
                        for i, delta in enumerate(entry.strategy_sum)]
            if not all(math.isfinite(value) for value in (*regrets, *averages)):
                raise ValueError("nonfinite search update; check utilities and root importance weights")
        if discount != 1.0:
            for node in self._nodes.values():
                node.regrets = [value * discount for value in node.regrets]
        for key, entry in pending.items():
            node = self._nodes.get(key)
            if node is None:
                node = _Node(entry.player, entry.actions, [0.0] * len(entry.actions),
                             [0.0] * len(entry.actions),
                             initial_policy=entry.policy if self.default_policy is not None else None)
                self._nodes[key] = node
            for index in range(len(entry.actions)):
                node.regrets[index] += entry.regrets[index]
                node.strategy_sum[index] += entry.strategy_sum[index]
            node.regret_updates += entry.regret_updates
            node.average_updates += entry.average_updates
        self.iterations += 1

    def solve(self, max_iterations: int, time_budget_seconds: float | None = None) -> SearchSolveStats:
        if not isinstance(max_iterations, int) or isinstance(max_iterations, bool) or max_iterations < 0:
            raise ValueError("max_iterations must be a nonnegative integer")
        if time_budget_seconds is not None and (
            not math.isfinite(time_budget_seconds) or time_budget_seconds < 0
        ):
            raise ValueError("time_budget_seconds must be finite and nonnegative")
        start = self._clock()
        self.deadline = None if time_budget_seconds is None else start + time_budget_seconds
        initial_iterations = self.iterations
        self._nodes_visited = self._terminal_evaluations = self._chance_samples = 0
        reason = "iteration_limit"
        try:
            for _ in range(max_iterations):
                self._check_deadline()
                pending: dict[str, _Pending] = {}
                self._iteration_nodes = 0
                average = self.iterations >= self.average_warmup_iterations
                for traverser in (0, 1):
                    root, weight = self.root_sampler(self.rng, traverser)
                    weight = float(weight)
                    if not math.isfinite(weight) or weight <= 0:
                        raise ValueError("root importance weight must be positive and finite")
                    self._traverse(root, traverser, weight, pending, average)
                self._check_deadline()
                self._commit(pending)
        except SearchBudgetExpired:
            reason = "time_limit"
        except _NodeLimitReached:
            reason = "node_limit"
        finally:
            self.deadline = None
        return SearchSolveStats(
            iterations_completed=self.iterations - initial_iterations,
            total_iterations=self.iterations,
            nodes_visited=self._nodes_visited,
            terminal_evaluations=self._terminal_evaluations,
            chance_samples=self._chance_samples,
            infosets=len(self._nodes),
            elapsed_seconds=max(0.0, self._clock() - start),
            stopped_reason=reason,
        )
