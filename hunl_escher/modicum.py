"""Depth-limited imperfect-information search around a frozen HUNL blueprint.

Paper-derived, not an exact reproduction of the 2018 Modicum agent. In
particular, we use four biased neural continuations on every depth cut,
external-sampling MCCFR, and a bounded public-action depth. There is no claim
of Reach-solving safety or convergence in a time-limited search. See
docs/p368_search_comparison.md for the experimental contract and differences.

The live policy boundary is DecisionView: no sampled world can be constructed
from the live opponent's private cards. Sampled worlds share information sets;
neither player's continuation choice can depend on the other's cards or choice.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass, replace
from itertools import combinations
from types import MappingProxyType
import math
import random
import time

import numpy as np

from .game import DecisionView, STACK_CHIPS
from .search_cfr import ExternalSamplingCFR, SearchBudgetExpired


HANDS = tuple(combinations(range(52), 2))
HAND_INDEX = {hand: index for index, hand in enumerate(HANDS)}
HAND_ARRAY = np.asarray(HANDS, dtype=np.int16)
CONTINUATIONS = ("blueprint", "fold_x10", "call_x10", "raise_x10")
BELIEF_POLICY_REVISION = 2


@dataclass(frozen=True)
class ModicumConfig:
    seed: int = 20261205
    iterations: int = 4096
    max_decision_seconds: float = 60.0
    public_depth: int = 3
    rollouts: int = 3
    focus_probability: float = 0.5
    observed_action_focus: float = 0.5
    range_floor: float = 1e-6
    minimum_root_visits: int = 16
    max_nodes_per_iteration: int = 100000
    policy_cache_size: int = 50000
    continuation_players: str = "opponent"

    def __post_init__(self):
        for name in ("iterations", "public_depth", "rollouts", "minimum_root_visits",
                     "max_nodes_per_iteration", "policy_cache_size"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if not math.isfinite(self.max_decision_seconds) or self.max_decision_seconds <= 0:
            raise ValueError("max_decision_seconds must be positive and finite")
        if not 0 <= self.focus_probability < 1:
            raise ValueError("focus_probability must leave full root support")
        if not 0 <= self.observed_action_focus < 1:
            raise ValueError("observed_action_focus must leave target action support")
        if not 0 < self.range_floor < 1:
            raise ValueError("range_floor must be strictly between zero and one")
        if self.continuation_players not in ("opponent", "both"):
            raise ValueError("continuation_players must be 'opponent' or 'both'")


def information_key(view: DecisionView) -> str:
    """Perfect recall within the exact learner action abstraction."""
    return repr((view.actor, tuple(sorted(view.hole_cards)), view.board_cards,
                 view.public_history))


def public_context(view: DecisionView) -> tuple:
    """A betting decision shared by every possible private holding."""
    return view.actor, view.board_cards, view.public_history


def continuation_key(state, player: int) -> str:
    # Cutoffs can occur immediately before board chance. Never reveal the
    # following street's cards in this choice. _cards here belongs to an
    # internally sampled world, not the live game.
    # This intentionally contains no continuation choices. In the both-player
    # gadget player 1 acts after player 0, without observing player 0's choice.
    return repr(("continuation", player,
                 tuple(sorted(state._cards[2 * player:2 * player + 2])),
                 state._cards[4:], state._public_history))


def normalise(probabilities):
    result = {int(a): float(p) for a, p in probabilities.items()}
    if not result or any(not math.isfinite(p) or p < 0 for p in result.values()):
        raise ValueError("Invalid action probabilities")
    mass = math.fsum(result.values())
    if mass <= 0:
        raise ValueError("Empty action probability mass")
    return {a: p / mass for a, p in result.items()}


def biased_continuation(probabilities, native_actions, choice):
    if choice not in range(len(CONTINUATIONS)):
        raise ValueError("Unknown continuation")
    result = {}
    for action, value in probabilities.items():
        native = native_actions[action]
        favoured = ((choice == 1 and native == 0) or
                    (choice == 2 and native == 1) or
                    (choice == 3 and native is not None and native >= 2))
        result[action] = value * (10 if favoured else 1)
    return normalise(result)


def draw(rng, probabilities):
    threshold = rng.random()
    last = None
    for action, value in probabilities.items():
        if value > 0:
            last = action
        threshold -= value
        if threshold < 0:
            return action
    if last is None:
        raise ValueError("Cannot sample empty distribution")
    return last


def native_from_code(code):
    if code == -1:
        return 0
    if code == -0.5:
        return 1
    if code > 0:
        return round(code * STACK_CHIPS)
    raise ValueError("Expected public betting action")


def rebuild_public(game, history, board, hands):
    """Replay ONLY public actions, supplying independent hypothetical cards."""
    state = game.new_initial_state()
    cards = (*hands[0], *hands[1], *board)
    cursor = 0
    for code in history:
        if code == 0:
            if cursor >= len(cards):
                raise ValueError("Missing observed board cards")
            state.apply_native_action(int(cards[cursor]))
            cursor += 1
        else:
            state.apply_native_action(native_from_code(code))
    if cursor < 4:
        raise ValueError("Search starts after private dealing")
    return state


class BlueprintOracle:
    """Batched range queries and bounded per-hand inference cache."""
    def __init__(self, blueprint, capacity):
        self.blueprint = blueprint
        self.capacity = capacity
        self.cache = OrderedDict()
        self.rows = 0
        self.deadline = None

    def check_budget(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise SearchBudgetExpired()

    def probabilities(self, view):
        return self.many([view])[0]

    def many(self, views):
        keys = [information_key(v) for v in views]
        missing = {key: view for key, view in zip(keys, views) if key not in self.cache}
        found = {}
        items = list(missing.items())
        for offset in range(0, len(items), 256):
            self.check_budget()
            batch = items[offset:offset + 256]
            if hasattr(self.blueprint, "feature_encoder") and hasattr(self.blueprint, "model"):
                torch = self.blueprint._torch
                features = np.stack([self.blueprint.feature_encoder.encode_decision(v) for _, v in batch])
                masks = np.asarray([v.legal_mask for _, v in batch], dtype=bool)
                with torch.inference_mode():
                    logits = self.blueprint.model(torch.as_tensor(features, dtype=torch.float32))
                    mask = torch.as_tensor(masks, dtype=torch.bool)
                    values = torch.softmax(logits.masked_fill(~mask, -1e21), dim=-1).cpu().numpy()
                policies = [normalise({a: float(row[a]) for a, legal in enumerate(v.legal_mask) if legal})
                            for row, (_, v) in zip(values, batch)]
            else:
                policies = [normalise(self.blueprint.action_probabilities_from_view(v)) for _, v in batch]
            self.rows += len(batch)
            found.update((key, p) for (key, _), p in zip(batch, policies))
        # Collect before eviction; a single range batch may exceed capacity.
        result = [self.cache[key] if key in self.cache else found[key] for key in keys]
        for key, value in found.items():
            self.cache[key] = value
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return result


class PublicBeliefs:
    """Factorised private-hand reach, with exact card-blocker conditioning.

    Each player's reach is a function of that player's hand and public history.
    The joint root distribution multiplies these two reaches and chance/card
    compatibility. A floor mixes each observed action likelihood toward a
    uniform legal policy; it prevents impossible posteriors after unseen play.

    Solver policies at hypothetical nodes are speculative. A returned decision
    commits a separate all-hand model (blueprint for unsupported holdings).
    Once an action is observed, its model is frozen, even if its likelihood
    has not yet been evaluated. Neural blueprint rows are evaluated lazily;
    the blueprint is fixed throughout the hand.
    """
    def __init__(self, game, oracle, floor):
        self.game, self.oracle, self.floor = game, oracle, floor
        self.likelihood_cache = {}
        self.speculative_policies = {}
        self.committed_policies = {}
        self.observed_policies = {}
        self.off_menu_actions = 0

    def remember(self, solver):
        """Retain hypothetical policies without rewriting played decisions."""
        for key, node in solver.nodes.items():
            if node.average_updates and not key.startswith("('continuation'"):
                self.speculative_policies[key] = dict(solver.strategy(key, node.legal_actions))
        self.likelihood_cache = {
            key: value for key, value in self.likelihood_cache.items()
            if key[0] in self.observed_policies or key[0] in self.committed_policies
        }

    @staticmethod
    def _freeze(policies):
        return MappingProxyType({hand: MappingProxyType(dict(policy))
                                 for hand, policy in policies.items()})

    def _speculative_at(self, view):
        policies = {}
        if not self.speculative_policies:
            return self._freeze(policies)
        for hand in HANDS:
            policy = self.speculative_policies.get(information_key(replace(view, hole_cards=hand)))
            if policy is not None:
                policies[hand] = policy
        return self._freeze(policies)

    def commit(self, view, probabilities, solver=None):
        """Commit this decision, including fallback, before returning to play.

        Only this accepted solver supplies counterfactual rows. Earlier
        hypothetical solves must not fill missing rows. With no accepted solve,
        every holding uses the blueprint; the actual returned row is explicit.
        Repeated queries may replace a decision until its action is observed.
        """
        context = public_context(view)
        if context in self.observed_policies:
            raise ValueError("Cannot change a decision after its action was observed")
        policies = {}
        if solver is not None:
            # The solver exposes nodes by copy; materialise that snapshot once.
            nodes = solver.nodes
            for hand in HANDS:
                key = information_key(replace(view, hole_cards=hand))
                node = nodes.get(key)
                if node is not None and node.average_updates:
                    policies[hand] = solver.strategy(key, node.legal_actions)
        policies[tuple(sorted(view.hole_cards))] = probabilities
        self.committed_policies[context] = self._freeze(policies)
        self.likelihood_cache = {key: value for key, value in self.likelihood_cache.items()
                                 if key[0] != context}

    def observe(self, view):
        """Freeze every past action before a new solve can change its model.

        This includes actions omitted from a subsequent root range because
        they lie inside the new local game. No neural inference is needed,
        so bookkeeping can finish even when the search budget has elapsed.
        """
        dummy = tuple(c for c in range(52) if c not in view.board_cards)[:4]
        state = self.game.new_initial_state()
        cursor = 0
        for code in view.public_history:
            if code == 0:
                card = dummy[cursor] if cursor < 4 else view.board_cards[cursor - 4]
                state.apply_native_action(int(card))
                cursor += 1
            else:
                acting_view = state.decision_view()
                context = public_context(acting_view)
                if context not in self.observed_policies:
                    snapshot = self.committed_policies.get(context)
                    if snapshot is None:
                        snapshot = self._speculative_at(acting_view)
                    self.observed_policies[context] = snapshot
                state.apply_native_action(native_from_code(code))

    def likelihood(self, view, native):
        context = public_context(view)
        cache_key = (context, native)
        if cache_key in self.likelihood_cache:
            return self.likelihood_cache[cache_key]
        valid = ~np.isin(HAND_ARRAY, view.board_cards).any(axis=1)
        indices = np.flatnonzero(valid)
        try:
            action = view.native_actions.index(native)
        except ValueError:
            # All current internal opponents use this same exact menu. Fail
            # closed for off-menu remote opponents; no silent action rounding.
            self.off_menu_actions += 1
            raise ValueError("Off-menu public action: expand the search abstraction before live API use")
        snapshot = self.observed_policies.get(context)
        if snapshot is None:
            snapshot = self.committed_policies.get(context)
        if snapshot is None:
            snapshot = self._speculative_at(view)
        # Evaluate only unsupported holdings. Committing/freezing a model does
        # not require precomputing 1,326 neural rows at the decision deadline.
        missing = [i for i in indices if HANDS[i] not in snapshot]
        policies = self.oracle.many([replace(view, hole_cards=HANDS[i]) for i in missing])
        fallbacks = dict(zip(missing, policies))
        values = np.zeros(len(HANDS))
        uniform = 1 / sum(view.legal_mask)
        for index in indices:
            policy = snapshot.get(HANDS[index])
            if policy is None:
                policy = fallbacks[index]
            values[index] = (1 - self.floor) * policy.get(action, 0.0) + self.floor * uniform
        values.flags.writeable = False
        self.likelihood_cache[cache_key] = values
        return values

    def at(self, view, stop=None):
        self.observe(view)
        history = view.public_history if stop is None else view.public_history[:stop]
        dummy = tuple(c for c in range(52) if c not in view.board_cards)[:4]
        state = self.game.new_initial_state()
        reach = np.ones((2, len(HANDS)), dtype=np.float64)
        cursor = 0
        for code in history:
            self.oracle.check_budget()
            if code == 0:
                card = dummy[cursor] if cursor < 4 else view.board_cards[cursor - 4]
                state.apply_native_action(int(card))
                if cursor >= 4:
                    reach[:, (HAND_ARRAY == card).any(axis=1)] = 0
                cursor += 1
            else:
                acting = state.current_player()
                native = native_from_code(code)
                reach[acting] *= self.likelihood(state.decision_view(), native)
                mass = reach[acting].sum()
                if mass <= 0 or not math.isfinite(mass):
                    raise ValueError("Inconsistent public belief distribution")
                reach[acting] /= mass
                state.apply_native_action(native)
        return state, reach


class JointRootSampler:
    """Full-support joint range proposal, focused without revealing hero cards.

    Focusing only affects the sampling proposal. Every regret/average update
    receives target/proposal importance weight, including opponent updates.
    The opponent's information key never contains the focused hand.
    """
    def __init__(self, game, public_state, reach, hero, hero_hand, focus):
        self.game, self.history = game, public_state._public_history
        self.board = public_state._cards[4:]
        self.hero, self.hero_hand, self.focus = hero, tuple(sorted(hero_hand)), focus
        self.reach = np.asarray(reach, dtype=np.float64).copy()
        if self.reach.shape != (2, len(HANDS)) or not np.isfinite(self.reach).all() or (self.reach < 0).any():
            raise ValueError("Invalid root ranges")
        other = self.reach[1 - hero]
        # Opponent mass containing either card (inclusion/exclusion). This is
        # exact and avoids storing a dense 1326 x 1326 compatibility matrix.
        by_card = np.bincount(HAND_ARRAY.ravel(), weights=np.repeat(other, 2), minlength=52)
        compatible = other.sum() - by_card[HAND_ARRAY[:, 0]] - by_card[HAND_ARRAY[:, 1]] + other
        self.marginal = self.reach[hero] * np.maximum(0, compatible)
        total = self.marginal.sum()
        if total <= 0:
            raise ValueError("No compatible root deals")
        self.marginal /= total
        self.focus_index = HAND_INDEX[self.hero_hand]
        if self.marginal[self.focus_index] <= 0:
            raise ValueError("Actual hero hand has zero posterior mass")
        self.proposal = (1 - focus) * self.marginal
        self.proposal[self.focus_index] += focus
        self.cdf = np.cumsum(self.proposal)

    def sample(self, rng):
        index = min(int(np.searchsorted(self.cdf, rng.random(), side="right")), len(HANDS) - 1)
        hand = HANDS[index]
        compatible = ~np.isin(HAND_ARRAY, hand).any(axis=1)
        weights = self.reach[1 - self.hero] * compatible
        cdf = np.cumsum(weights)
        other_index = min(int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right")), len(HANDS) - 1)
        hands = (hand, HANDS[other_index]) if self.hero == 0 else (HANDS[other_index], hand)
        state = rebuild_public(self.game, self.history, self.board, hands)
        return state, float(self.marginal[index] / self.proposal[index])


class SearchContext:
    def __init__(self, oracle, config, hero, root_street, deadline, rng):
        self.oracle, self.config, self.hero = oracle, config, hero
        self.root_street, self.deadline, self.rng = root_street, deadline, rng
        self.rollout_count = 0

    def check_budget(self):
        if time.monotonic() >= self.deadline:
            raise SearchBudgetExpired()

    def rollout_value(self, state, choice):
        # An integer is the original opponent-only contract. A pair assigns a
        # continuation to each physical seat, independent of the searcher seat.
        if isinstance(choice, tuple):
            if len(choice) != 2 or any(type(c) is not int or c not in range(4) for c in choice):
                raise ValueError("Expected one valid continuation per player")
            choices = choice
        else:
            if type(choice) is not int or choice not in range(4):
                raise ValueError("Unknown continuation")
            choices = (0, choice) if self.hero == 0 else (choice, 0)
        values = np.zeros(2)
        for _ in range(self.config.rollouts):
            self.check_budget()
            current = state.clone()
            while not current.is_terminal():
                self.check_budget()
                if current.is_chance_node():
                    action = draw(self.rng, dict(current.chance_outcomes()))
                    current.apply_action(action)
                else:
                    view = current.decision_view()
                    probabilities = self.oracle.probabilities(view)
                    if view.actor != self.hero or isinstance(choice, tuple):
                        probabilities = biased_continuation(probabilities, view.native_actions,
                                                             choices[view.actor])
                    current.apply_action(draw(self.rng, probabilities))
            values += np.asarray(current.returns(), dtype=float) / 100
            self.rollout_count += 1
        return tuple(values / self.config.rollouts)


class SearchState:
    """Depth-limited game with hidden continuation choices at its boundary.

    In both-player mode a simultaneous choice is represented sequentially:
    physical player 0 chooses first, then player 1 chooses without observing
    that action. Neither choice changes the public poker state. The existing
    information keys reveal only the acting player's cards and public history.
    """
    def __init__(self, state, context, depth=0, value=None, continuation_choices=()):
        self.state, self.context, self.depth, self.value = state, context, depth, value
        self.continuation_choices = continuation_choices

    def is_terminal(self):
        return self.value is not None or self.state.is_terminal()

    def _cutoff(self):
        if self.is_terminal():
            return False
        if self.state._spent() == (STACK_CHIPS, STACK_CHIPS):
            return False  # No remaining decisions: sample the actual showdown.
        if self.depth >= self.context.config.public_depth:
            return True
        # The early-street depth limit is BEFORE next-street public chance.
        # Later streets may continue across chance, unless the explicit public
        # action cap is reached. All-in runouts have no strategic leaf choice.
        return (self.context.root_street < 2 and self.depth > 0 and
                self.state.is_chance_node())

    def is_chance_node(self):
        return not self._cutoff() and self.state.is_chance_node()

    def current_player(self):
        if self.is_terminal():
            return -2
        if self._cutoff():
            return (len(self.continuation_choices)
                    if self.context.config.continuation_players == "both"
                    else 1 - self.context.hero)
        return self.state.current_player()

    def legal_actions(self):
        return tuple(range(4)) if self._cutoff() else self.state.legal_actions()

    def chance_outcomes(self):
        return self.state.chance_outcomes()

    def information_state_string(self, player):
        if player != self.current_player():
            raise ValueError("Only acting player's information key is defined")
        if self._cutoff():
            return continuation_key(self.state, player)
        return information_key(self.state.decision_view())

    def returns(self):
        return self.value if self.value is not None else tuple(x / 100 for x in self.state.returns())

    def child(self, action):
        self.context.check_budget()
        if self._cutoff():
            if action not in range(4):
                raise ValueError("Unknown continuation")
            if self.context.config.continuation_players == "both":
                choices = (*self.continuation_choices, action)
                if len(choices) == 1:
                    return SearchState(self.state, self.context, self.depth,
                                       continuation_choices=choices)
                return SearchState(self.state, self.context, self.depth,
                                   self.context.rollout_value(self.state, choices))
            return SearchState(self.state, self.context, self.depth,
                               self.context.rollout_value(self.state, action))
        chance = self.state.is_chance_node()
        return SearchState(self.state.child(action), self.context, self.depth + (not chance))


class ModicumPolicy:
    """Search wrapper; the frozen average policy is also the explicit fallback."""
    def __init__(self, game, blueprint, config=None):
        self.game, self.blueprint = game, blueprint
        self.config = config or ModicumConfig()
        self.rng = random.Random(self.config.seed)
        self._stats = Counter()
        self.reset_hand()

    def reset_hand(self):
        self.oracle = BlueprintOracle(self.blueprint, self.config.policy_cache_size)
        self.beliefs = PublicBeliefs(self.game, self.oracle, self.config.range_floor)
        self.last_history = ()
        self.hero = None
        self.hand = None

    def diagnostics(self):
        return dict(self._stats)

    def action_probabilities(self, state, player_id=None):
        # This is the ONLY call on the live full state. Everything below uses
        # a public observation and generated hypothetical deals.
        view = state.decision_view()
        if player_id is not None and player_id != view.actor:
            raise ValueError("Search policy can act only for the current player")
        return self.action_probabilities_from_view(view)

    def action_probabilities_from_view(self, view):
        if view.actor != view.player:
            raise ValueError("Search requires the acting player's observation")
        if (self.hero is not None and (self.hero != view.actor or self.hand != tuple(sorted(view.hole_cards))
                or view.public_history[:len(self.last_history)] != self.last_history)):
            self.reset_hand()
        self.hero, self.hand = view.actor, tuple(sorted(view.hole_cards))
        started = time.monotonic()
        deadline = started + self.config.max_decision_seconds
        rows_before = self.oracle.rows
        self._stats["decisions"] += 1
        # Freeze all observed actions, not just the prefix before the local
        # root. This bookkeeping is cheap and must survive search timeouts.
        self.beliefs.observe(view)
        fallback = self.oracle.probabilities(view)
        self.oracle.deadline = deadline
        try:
            try:
                result, solver = self._search(view, deadline, fallback)
            except SearchBudgetExpired:
                self._stats["fallback_decisions"] += 1
                self._stats["stop_preprocessing_time_limit"] += 1
                result, solver = fallback, None
            self.beliefs.commit(view, result, solver)
            if solver is not None:
                self.beliefs.remember(solver)
        finally:
            self.oracle.deadline = None
            self.last_history = view.public_history
            self._stats["inference_rows"] += self.oracle.rows - rows_before
            self._stats["decision_seconds"] += time.monotonic() - started
        return result

    def _search(self, view, deadline, fallback):
        # Root immediately before the latest opponent action on this street.
        # This retains the action's alternatives in the range update. At a
        # street boundary root at the new decision, using the remembered prior
        # solution (blueprint for unvisited hands) to update the preceding range.
        dummy = tuple(c for c in range(52) if c not in view.board_cards)[:4]
        replay = self.game.new_initial_state()
        cursor, root_stop = 0, len(view.public_history)
        for index, code in enumerate(view.public_history):
            self.oracle.check_budget()
            if code == 0:
                card = dummy[cursor] if cursor < 4 else view.board_cards[cursor - 4]
                replay.apply_native_action(card)
                cursor += 1
                root_stop = len(view.public_history)
            else:
                if replay.current_player() != view.actor:
                    root_stop = index
                else:
                    root_stop = len(view.public_history)
                replay.apply_native_action(native_from_code(code))
        root, reach = self.beliefs.at(view, root_stop)
        sampler = JointRootSampler(self.game, root, reach, view.actor, view.hole_cards,
                                   self.config.focus_probability)
        context = SearchContext(self.oracle, self.config, view.actor,
                                root.decision_view().street, deadline,
                                random.Random(self.rng.getrandbits(64)))

        def sample(rng, traverser):
            sampled, weight = sampler.sample(rng)
            return SearchState(sampled, context), weight

        def initial_policy(state):
            if state._cutoff():
                return {a: 0.25 for a in range(4)}
            return self.oracle.probabilities(state.state.decision_view())

        def proposal_policy(state, target):
            # Only sampling changes: keep all root alternatives in the game.
            # Corrected external sampling targets the already-observed action
            # more often; the solver accounts for sigma(a)/q(a) at every update.
            if state.depth == 0 and root_stop < len(view.public_history):
                native = native_from_code(view.public_history[root_stop])
                index = state.state.decision_view().native_actions.index(native)
                focus = self.config.observed_action_focus
                return {a: (1 - focus) * p + focus * (a == index) for a, p in target.items()}
            return target

        solver = ExternalSamplingCFR(sample, seed=self.rng.getrandbits(64),
            default_policy=initial_policy, proposal_policy=proposal_policy,
            max_nodes_per_iteration=self.config.max_nodes_per_iteration)
        stats = solver.solve(self.config.iterations,
                             time_budget_seconds=max(0, deadline - time.monotonic()))
        self._stats["completed_iterations"] += stats.iterations_completed
        self._stats["rollouts"] += context.rollout_count
        self._stats["search_nodes"] += stats.nodes_visited
        self._stats["stop_" + stats.stopped_reason] += 1
        node = solver.nodes.get(information_key(view))
        visits = 0 if node is None else min(node.average_updates, node.regret_updates)
        self._stats["root_visits"] += visits
        if visits >= self.config.minimum_root_visits:
            result = solver.strategy(information_key(view), tuple(fallback), default=fallback)
            self._stats["searched_decisions"] += 1
            self._stats["policy_l1_change"] += sum(abs(result[a] - fallback[a]) for a in fallback)
        else:
            result = fallback
            self._stats["fallback_decisions"] += 1
            solver = None
        return result, solver
