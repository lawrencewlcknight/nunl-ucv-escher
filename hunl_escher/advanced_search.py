"""Range-vector terminal solving plus blueprint-anchored bilateral early search.

This is a new experimental search policy, not a claim to reproduce Modicum.
Turn/river use the full-range terminal solver. Preflop/flop retain the blueprint
by default. An optional experimental linear MCCFR solver uses private-hand
buckets and hidden bilateral continuation choices at the round boundary.
No learned public-belief value network
is assumed. Opponent history uses the frozen blueprint; our own history uses
the complete strategy actually committed at each decision, including fallback.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import hashlib
import math
import random
import time

import numpy as np

from .game import STACK_CHIPS
from .modicum import (BlueprintOracle, HANDS, HAND_ARRAY, HAND_INDEX,
                      JointRootSampler, PublicBeliefs, draw, normalise,
                      public_context)
from .search_cfr import ExternalSamplingCFR, SearchBudgetExpired
from .strategic_features import rank_cards


ADVANCED_SEARCH_REVISION = 1
BELIEF_POLICY_REVISION = 3
DEADLINE_FINALIZATION_REVISION = 2


def finalization_reserve(seconds):
    """Reserve time inside the caller budget for rows and immutable snapshots."""
    return min(.5, max(0., seconds) * .05)


@dataclass(frozen=True)
class AdvancedSearchConfig:
    seed: int = 20261206
    max_decision_seconds: float = 60.
    early_search_enabled: bool = False
    early_iterations: int = 32768
    early_buckets: int = 128
    early_rollouts: int = 3
    early_min_updates: int = 16
    early_prior_updates: int = 64
    early_max_mixture: float = .8
    early_min_opponent_coverage: float = .5
    range_floor: float = 1e-6
    policy_cache_size: int = 100000
    max_nodes_per_iteration: int = 100000
    late_iterations: int = 4096
    late_min_iterations: int = 64
    turn_min_iterations: int = 512
    late_average_delay: int = 16
    late_max_raises: int = 2
    late_max_nodes: int = 32768
    late_prior_iterations: int = 64
    late_max_mixture: float = 1.
    late_min_board_samples: int = 48
    turn_min_updates_per_board: int = 4
    river_certificate_tolerance_bb: float = .01

    def __post_init__(self):
        if type(self.early_search_enabled) is not bool:
            raise ValueError('early_search_enabled must be a boolean')
        for name in ('early_iterations', 'early_buckets', 'early_rollouts',
                     'early_min_updates', 'early_prior_updates', 'policy_cache_size',
                     'max_nodes_per_iteration', 'late_iterations', 'late_min_iterations', 'turn_min_iterations',
                     'late_max_raises', 'late_max_nodes', 'late_prior_iterations',
                     'late_min_board_samples', 'turn_min_updates_per_board'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError('seed must be a nonnegative integer')
        if type(self.late_average_delay) is not int or self.late_average_delay < 0:
            raise ValueError('late_average_delay must be a nonnegative integer')
        if self.early_buckets % 8 or self.late_min_board_samples > 48:
            raise ValueError('early_buckets must be divisible by eight; board minimum <=48')
        if not math.isfinite(self.max_decision_seconds) or self.max_decision_seconds <= 0:
            raise ValueError('max_decision_seconds must be positive and finite')
        if not 0 <= self.range_floor < 1:
            raise ValueError('range_floor must be in [0,1)')
        if not math.isfinite(self.river_certificate_tolerance_bb) or self.river_certificate_tolerance_bb < 0:
            raise ValueError('river_certificate_tolerance_bb must be finite and nonnegative')
        for name in ('early_max_mixture', 'late_max_mixture', 'early_min_opponent_coverage'):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f'{name} must be in (0,1]')


class LinearMCCFR(ExternalSamplingCFR):
    """Linear-weighted signed external-sampling CFR with a useful zero-regret prior.

    Weight both regret and average increments by the global completed iteration
    number. This is equivalent to discounting old sums by (t-1)/t, without a
    scan of every unvisited information set. Cumulative sampled regrets are
    never clipped. When all regrets are nonpositive, regret matching permits
    any distribution; retain the fixed initial blueprint instead of uniform.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, preserve_default_until_regret_update=True, **kwargs)

    def _lookup(self, state, pending):
        key = state.information_state_string(state.current_player())
        was_pending = key in pending
        entry = super()._lookup(state, pending)
        committed = self._nodes.get(key)
        if (not was_pending and committed is not None and committed.initial_policy is not None
                and max(committed.regrets) <= 0):
            entry.policy = committed.initial_policy
        return entry

    def current_strategy(self, information_key, legal_actions):
        result = super().current_strategy(information_key, legal_actions)
        node = self._nodes.get(information_key)
        if node is not None and node.initial_policy is not None and max(node.regrets) <= 0:
            return dict(zip(node.actions, node.initial_policy))
        return result

    def _commit(self, pending):
        weight = self.iterations + 1
        for entry in pending.values():
            entry.regrets = [weight * value for value in entry.regrets]
            entry.strategy_sum = [weight * value for value in entry.strategy_sum]
        super()._commit(pending)


class CommittedBeliefs(PublicBeliefs):
    """Exact own-action snapshots; no speculative search-policy feedback."""
    def __init__(self, game, oracle, floor):
        super().__init__(game, oracle, floor)
        self.own_contexts = set()

    def remember(self, solver):
        raise RuntimeError('Advanced search must never remember speculative policies')

    def commit_rows(self, view, rows, actual):
        context = public_context(view)
        if context in self.observed_policies:
            raise ValueError('Cannot rewrite an observed action')
        if rows is None:
            super().commit(view, actual)
        else:
            policies = {HANDS[index]: row for index, row in rows.items()}
            if policies[tuple(sorted(view.hole_cards))] != actual:
                raise ValueError('Played policy differs from its committed all-hand model')
            self.committed_policies[context] = self._freeze(policies)
            self.likelihood_cache = {k: v for k, v in self.likelihood_cache.items() if k[0] != context}
        self.own_contexts.add(context)

    def likelihood(self, view, native):
        # An opponent-model floor is explicit robustness to misspecification.
        # Our own strategy is known, so smoothing it would invent probabilities
        # for actions which the returned policy never takes.
        floor = self.floor
        if public_context(view) in self.own_contexts:
            self.floor = 0.
        try:
            return super().likelihood(view, native)
        finally:
            self.floor = floor


def hand_buckets(board, count=128):
    """169 rank/suited preflop classes, or public-board strength/draw buckets.

    Flop abstraction uses current made-hand rank quantiles and three draw bits
    (four-flush, four-to-straight, overcard). This is explicitly an abstraction,
    not a learned equity model. Its label stays fixed throughout the round and
    continuation choice, preserving abstract perfect recall within this solve.
    """
    board = tuple(board)
    valid = ~np.isin(HAND_ARRAY, board).any(axis=1)
    labels = np.full(len(HANDS), -1, dtype=np.int16)
    if not board:
        ranks = HAND_ARRAY // 4
        high, low = np.max(ranks, axis=1), np.min(ranks, axis=1)
        pair = high == low
        suited = HAND_ARRAY[:, 0] % 4 == HAND_ARRAY[:, 1] % 4
        nonpair = high * (high - 1) // 2 + low
        labels[:] = np.where(pair, high, 13 + nonpair + 78 * ~suited)
        return labels
    if len(board) != 3 or type(count) is not int or count < 8 or count % 8:
        raise ValueError('Early abstraction requires a flop and a bucket count divisible by eight')
    cards = np.column_stack((HAND_ARRAY[valid], np.tile(board, (int(valid.sum()), 1))))
    rank = rank_cards(cards)[0]
    ordered = np.sort(rank)
    percentile = (np.searchsorted(ordered, rank, 'left') +
                  np.searchsorted(ordered, rank, 'right')) / (2 * len(rank))
    strength = np.minimum(count // 8 - 1, (percentile * (count // 8)).astype(int))
    suits = cards % 4
    flush_draw = np.max(np.stack([(suits == s).sum(axis=1) for s in range(4)]), axis=0) == 4
    ranks = cards // 4
    windows = (0x100F, *(31 << start for start in range(9)))
    bits = np.bitwise_or.reduce(1 << ranks, axis=1)
    straight_draw = np.zeros(len(cards), dtype=bool)
    for window in windows:
        matches = sum(((bits & window) & (1 << r)) != 0 for r in range(13))
        straight_draw |= matches == 4
    overcard = (HAND_ARRAY[valid] // 4 > max(c // 4 for c in board)).any(axis=1)
    labels[valid] = strength * 8 + flush_draw + 2 * straight_draw + 4 * overcard
    return labels


def _marginal(reach, actor):
    other = reach[1 - actor]
    by_card = np.bincount(HAND_ARRAY.ravel(), weights=np.repeat(other, 2), minlength=52)
    mass = reach[actor] * np.maximum(0., other.sum() - by_card[HAND_ARRAY[:, 0]]
                                   - by_card[HAND_ARRAY[:, 1]] + other)
    if mass.sum() <= 0:
        raise ValueError('No compatible private deals')
    return mass / mass.sum()


def balanced_sampler(game, public, reach, actor, labels):
    """Mix target sampling with equal bucket coverage; retain exact p/q weights."""
    marginal = _marginal(reach, actor)
    representative = HANDS[int(np.flatnonzero(marginal > 0)[0])]
    sampler = JointRootSampler(game, public, reach, actor, representative, 0.)
    balanced = np.zeros(len(HANDS))
    buckets = np.unique(labels[marginal > 0])
    for bucket in buckets:
        mask = labels == bucket
        balanced[mask] = marginal[mask] / marginal[mask].sum() / len(buckets)
    sampler.proposal = .5 * marginal + .5 * balanced
    sampler.proposal /= sampler.proposal.sum()
    sampler.cdf = np.cumsum(sampler.proposal)
    sampler.cdf /= sampler.cdf[-1]
    return sampler


def _bias(probabilities, native_actions, choice):
    if choice not in range(4):
        raise ValueError('Invalid continuation choice')
    return normalise({a: p * (5. if ((choice == 1 and native_actions[a] == 0)
                        or (choice == 2 and native_actions[a] == 1)
                        or (choice == 3 and native_actions[a] >= 2)) else 1.)
                      for a, p in probabilities.items()})


class EarlyContext:
    def __init__(self, oracle, config, root_view, reach, deadline, seed):
        self.oracle, self.config, self.deadline = oracle, config, deadline
        self.labels = hand_buckets(root_view.board_cards, config.early_buckets)
        self.marginals = [_marginal(reach, p) for p in (0, 1)]
        self.seed, self.sample_number = seed, 0
        self.defaults, self.metadata = {}, {}
        self.rollout_count = self.inference_batches = 0

    def check(self):
        if time.monotonic() >= self.deadline:
            raise SearchBudgetExpired()

    def key(self, state):
        actor = state.current_player()
        holes = state.state._cards[2 * actor:2 * actor + 2]
        bucket = int(self.labels[HAND_INDEX[tuple(sorted(holes))]])
        key = repr(('early', state.cutoff(), actor, bucket,
                    state.state._cards[4:], state.state._public_history))
        self.metadata[key] = actor, bucket, state.cutoff(), state.depth
        return key

    def initial(self, state):
        if state.cutoff():
            return {a: .25 for a in range(4)}
        key = self.key(state)
        if key not in self.defaults:
            view = state.state.decision_view()
            bucket = self.metadata[key][1]
            indices = np.flatnonzero(self.labels == bucket)
            policies = self.oracle.many([replace(view, hole_cards=HANDS[i]) for i in indices])
            weights = self.marginals[view.actor][indices]
            weights = weights / weights.sum() if weights.sum() else np.full(len(indices), 1 / len(indices))
            actions = state.legal_actions()
            values = {a: sum(w * row.get(a, 0.) for w, row in zip(weights, policies)) for a in actions}
            self.defaults[key] = normalise(values)
        return self.defaults[key]

    def rollout_value(self, state, choices, sample_number):
        """Batched continuations, coupled by deal and per-seat action uniforms.

        A fresh root draw gets a fresh nonce. Sibling continuation choices use
        common random numbers, but no old payoff estimates are cached/reused.
        This reduces variance without changing each continuation's expectation.
        """
        self.check()
        identity = (self.seed, sample_number, state._public_history, state._cards)
        seed = int.from_bytes(hashlib.blake2b(repr(identity).encode(), digest_size=8).digest(), 'little')
        worlds, decks, actions, cursors = [], [], [], []
        remaining = [c for c in range(52) if c not in state._cards]
        for child in np.random.SeedSequence(seed).spawn(self.config.early_rollouts):
            streams = child.spawn(3)
            worlds.append(state.clone())
            decks.append(np.random.default_rng(streams[0]).permutation(remaining))
            actions.append([random.Random(int(s.generate_state(1, dtype=np.uint64)[0])) for s in streams[1:]])
            cursors.append(0)
        for _ in range(state.get_game().max_game_length() + 16):
            self.check()
            live, views = [], []
            for index, current in enumerate(worlds):
                while not current.is_terminal() and current.is_chance_node():
                    current.apply_action(int(decks[index][cursors[index]]))
                    cursors[index] += 1
                if not current.is_terminal():
                    live.append(index)
                    views.append(current.decision_view())
            if not live:
                self.rollout_count += len(worlds)
                return tuple(np.mean([s.returns() for s in worlds], axis=0) / 100.)
            self.inference_batches += 1
            probabilities = self.oracle.many(views)
            for index, view, policy in zip(live, views, probabilities):
                biased = _bias(policy, view.native_actions, choices[view.actor])
                worlds[index].apply_action(draw(actions[index][view.actor], biased))
        raise RuntimeError('Continuation exceeded engine hand-length bound')


class EarlyState:
    def __init__(self, state, context, depth=0, raises=0, choices=(), value=None, sample_number=0):
        self.state, self.context, self.depth, self.raises = state, context, depth, raises
        self.choices, self.value, self.sample_number = choices, value, sample_number

    def is_terminal(self): return self.value is not None or self.state.is_terminal()

    def cutoff(self):
        return (not self.is_terminal() and self.depth > 0 and self.state.is_chance_node()
                and self.state._spent() != (STACK_CHIPS, STACK_CHIPS))

    def is_chance_node(self): return not self.cutoff() and self.state.is_chance_node()
    def chance_outcomes(self): return self.state.chance_outcomes()
    def current_player(self): return len(self.choices) if self.cutoff() else self.state.current_player()

    def legal_actions(self):
        if self.cutoff():
            return tuple(range(4))
        if self.state.is_chance_node():
            return self.state.legal_actions()
        view = self.state.decision_view()
        # Action abstraction, not an artificial payoff/depth truncation. The
        # call/check branches always play the round to its real boundary.
        selected = tuple(a for a in self.state.legal_actions()
                         if view.native_actions[a] in (0, 1) or
                         (self.raises < 2 and view.action_menu[a] in ('half_pot', 'pot', 'all_in')))
        return selected

    def information_state_string(self, player):
        if player != self.current_player():
            raise ValueError('Only the acting player has a decision information set')
        return self.context.key(self)

    def returns(self): return self.value if self.value is not None else tuple(v / 100 for v in self.state.returns())

    def child(self, action):
        self.context.check()
        if self.cutoff():
            choices = (*self.choices, action)
            value = self.context.rollout_value(self.state, choices, self.sample_number) if len(choices) == 2 else None
            return EarlyState(self.state, self.context, self.depth, self.raises, choices, value, self.sample_number)
        chance = self.state.is_chance_node()
        raised = not chance and self.state.decision_view().native_actions[action] >= 2
        return EarlyState(self.state.child(action), self.context, self.depth + (not chance),
                          self.raises + raised, sample_number=self.sample_number)


class AdvancedSearchPolicy:
    """Frozen P368 wrapper; the live full-state boundary is only DecisionView."""
    def __init__(self, game, blueprint, config=None):
        self.game, self.blueprint = game, blueprint
        self.config = config or AdvancedSearchConfig()
        self.rng = random.Random(self.config.seed)
        self._stats = Counter()
        self.reset_hand()

    def reset_hand(self):
        self.oracle = BlueprintOracle(self.blueprint, self.config.policy_cache_size)
        self.beliefs = CommittedBeliefs(self.game, self.oracle, self.config.range_floor)
        self.hero, self.hand, self.last_history = None, None, ()
        self.last_rows = None

    def diagnostics(self): return dict(self._stats)

    def action_probabilities(self, state, player_id=None):
        view = state.decision_view()
        if player_id is not None and player_id != view.actor:
            raise ValueError('Only the acting player may search')
        return self.action_probabilities_from_view(view)

    def _search_enabled_for_street(self, street):
        """Dispatch hook; all agents retain the same deadline/commit boundary."""
        return street >= 2 or self.config.early_search_enabled

    def action_probabilities_from_view(self, view, *, decision_deadline=None):
        """Choose and commit one policy within a cooperative search budget.

        An optional absolute monotonic deadline includes time already spent by
        an outer inference caller. Blueprint fallback and belief bookkeeping
        still finish when that deadline expires; native calls are not forcibly
        interrupted, so the caller must separately enforce a send deadline.
        """
        if decision_deadline is not None and not math.isfinite(decision_deadline):
            raise ValueError('decision_deadline must be finite')
        if view.actor != view.player:
            raise ValueError('Search requires the acting player observation')
        if (self.hero is not None and (self.hero != view.actor or
                self.hand != tuple(sorted(view.hole_cards)) or
                view.public_history[:len(self.last_history)] != self.last_history)):
            self.reset_hand()
        self.hero, self.hand = view.actor, tuple(sorted(view.hole_cards))
        started, before = time.monotonic(), self.oracle.rows
        deadline = started + self.config.max_decision_seconds
        if decision_deadline is not None:
            deadline = min(deadline, decision_deadline)
        self._stats['decisions'] += 1
        self._stats[f'street_{view.street}_decisions'] += 1
        self.beliefs.observe(view)
        fallback = self.oracle.probabilities(view)
        self.oracle.deadline = deadline
        rows, applied = None, False
        try:
            if not self._search_enabled_for_street(view.street):
                # A frozen blueprint snapshot is sufficient here. Reconstruct
                # the complete historical ranges only when late search needs
                # them, avoiding all-hand inference on blueprint-only streets.
                self._stats['blueprint_street_decisions'] += 1
            else:
                # Observation and the mandatory actual-hand fallback are part
                # of the caller's budget, even though they must be allowed to
                # finish so any returned action has a consistent commitment.
                self.oracle.check_budget()
                public, reach = self.beliefs.at(view)
                indices = np.flatnonzero(~np.isin(HAND_ARRAY, view.board_cards).any(axis=1))
                blueprint = dict(zip(indices, self.oracle.many([replace(view, hole_cards=HANDS[i]) for i in indices])))
                self.oracle.check_budget()
                if view.street < 2:
                    rows, applied = self._early(view, public, reach, blueprint, deadline)
                else:
                    rows, applied = self._late(view, public, reach, blueprint, deadline)
        except SearchBudgetExpired:
            self._stats['stop_preprocessing_time_limit'] += 1
        finally:
            self.oracle.deadline = None
        if rows is not None and time.monotonic() >= deadline:
            # All-hand row assembly also costs time after the solver's last
            # cooperative check. Do not deploy a strategy completed too late.
            rows, applied = None, False
            self._stats['stop_finalization_time_limit'] += 1
        result = fallback if rows is None else rows[HAND_INDEX[tuple(sorted(view.hole_cards))]]
        self.beliefs.commit_rows(view, rows, result)
        if rows is not None and time.monotonic() >= deadline:
            # Freezing a complete all-hand snapshot can itself consume the
            # remaining reserve. The current action has not been observed, so
            # replace only this commitment with the fallback actually returned.
            rows, applied, result = None, False, fallback
            self.beliefs.commit_rows(view, None, result)
            self._stats['stop_finalization_time_limit'] += 1
        self.last_rows, self.last_history = rows, view.public_history
        planned_blueprint = not self._search_enabled_for_street(view.street)
        if not planned_blueprint:
            self._stats['searched_decisions' if applied else 'fallback_decisions'] += 1
        self._stats[f'street_{view.street}_searched'] += int(applied)
        self._stats['policy_l1_change'] += sum(abs(result.get(a, 0.) - fallback[a]) for a in fallback)
        self._stats['decision_seconds'] += time.monotonic() - started
        self._stats['inference_rows'] += self.oracle.rows - before
        return result

    def _early(self, view, public, reach, blueprint, deadline):
        config = self.config
        context = EarlyContext(self.oracle, config, view, reach, deadline, self.rng.getrandbits(64))
        samplers = [balanced_sampler(self.game, public, reach, p, context.labels) for p in (0, 1)]

        def sample(rng, traverser):
            state, weight = samplers[traverser].sample(rng)
            context.sample_number += 1
            return EarlyState(state, context, sample_number=context.sample_number), weight

        solver = LinearMCCFR(sample, seed=self.rng.getrandbits(64), default_policy=context.initial,
                            max_nodes_per_iteration=config.max_nodes_per_iteration)
        stats = solver.solve(config.early_iterations, max(0., deadline - time.monotonic()))
        self._stats['early_completed_iterations'] += stats.iterations_completed
        self._stats['early_rollouts'] += context.rollout_count
        self._stats['early_inference_batches'] += context.inference_batches
        self._stats['early_search_nodes'] += stats.nodes_visited
        self._stats['early_stop_' + stats.stopped_reason] += 1
        nodes = solver.nodes
        coverage = [np.zeros(len(HANDS)), np.zeros(len(HANDS))]
        opponent = 1 - view.actor
        for key, node in nodes.items():
            actor, bucket, continuation, depth = context.metadata[key]
            # Count evidence on opponent's first responding decisions; deeper
            # isolated visits cannot substitute for coverage at those roots.
            if actor == opponent and (continuation or depth == 1):
                enough = min(node.regret_updates, node.average_updates) >= config.early_min_updates
                if enough:
                    coverage[int(continuation)][context.labels == bucket] = 1.
        response_mass, continuation_mass = [float(row @ context.marginals[opponent]) for row in coverage]
        coverage_mass = min(response_mass, continuation_mass)
        self._stats['early_opponent_response_coverage_sum'] += response_mass
        self._stats['early_opponent_continuation_coverage_sum'] += continuation_mass
        allowed = coverage_mass >= config.early_min_opponent_coverage
        if not allowed:
            self._stats['early_rejected_coverage'] += 1
            return blueprint, False
        rows, applied = {}, False
        actual_index = HAND_INDEX[tuple(sorted(view.hole_cards))]
        for index, prior in blueprint.items():
            # The same abstract strategy is mixed with each hand's own neural
            # blueprint. This complete all-hand map is what beliefs commit.
            bucket = int(context.labels[index])
            key = repr(('early', False, view.actor, bucket, view.board_cards, view.public_history))
            node = nodes.get(key)
            updates = 0 if node is None else min(node.regret_updates, node.average_updates)
            weight = config.early_max_mixture * updates / (updates + config.early_prior_updates)
            if updates < config.early_min_updates:
                weight = 0.
            learned = {} if node is None else solver.strategy(key, node.legal_actions)
            rows[index] = normalise({a: (1 - weight) * p + weight * learned.get(a, 0.) for a, p in prior.items()})
            if index == actual_index:
                applied = weight > 0
                self._stats['early_actual_bucket_updates'] += updates
                self._stats['early_mixture_sum'] += weight
        return rows, applied

    def _late(self, view, public, reach, blueprint, deadline):
        from .range_search import RangeSearch, RangeSearchLimit
        config = self.config
        try:
            solver = RangeSearch(self.game, public, reach, self.oracle,
                             seed=self.rng.getrandbits(64), max_raises=config.late_max_raises,
                             max_nodes=config.late_max_nodes, average_delay=config.late_average_delay,
                             deadline=deadline, future_initialization='uniform')
        except RangeSearchLimit:
            self._stats['late_stop_structural_limit'] += 1
            return blueprint, False
        # Reserve a small part of the existing decision budget for an exact
        # restricted-game maturity check. It does not certify the deployed
        # root mixture or future re-solves as safe in the complete HUNL game.
        remaining = max(0., deadline - time.monotonic())
        finish_reserve = finalization_reserve(remaining)
        certificate_reserve = min(1., remaining * .1) if view.street == 3 else 0.
        # Turn sweeps previously ran to the final return deadline, so a mature
        # time-limited strategy was necessarily discarded during row assembly.
        # Both streets now finish optional work before committing the action.
        stats = solver.advance(config.late_iterations,
                               deadline=deadline - certificate_reserve - finish_reserve)
        self._stats['late_completed_iterations'] += stats['iterations']
        self._stats['late_stop_' + stats['stopped_reason']] += 1
        if stats['stopped_reason'] == 'nonfinite_update':
            self._stats['late_rejected_nonfinite'] += 1
            return blueprint, False
        minimum = max(config.late_min_iterations, config.turn_min_iterations) if view.street == 2 else config.late_min_iterations
        if stats['iterations'] < minimum:
            self._stats['late_rejected_iterations'] += 1
            return blueprint, False
        board_counts = list(stats.get('turn_board_counts', {}).values())
        if view.street == 2 and (stats.get('turn_distinct_boards', 0) < config.late_min_board_samples
                or not board_counts or min(board_counts) < config.turn_min_updates_per_board):
            self._stats['late_rejected_board_coverage'] += 1
            return blueprint, False
        if view.street == 3:
            certificate = solver.river_certificate(deadline=deadline - finish_reserve)
            if certificate is None:
                self._stats['river_rejected_certificate_timeout'] += 1
                return blueprint, False
            self._stats['river_certificate_count'] += 1
            self._stats['river_search_nash_conv_bb_sum'] += certificate['search_nash_conv_bb']
            self._stats['river_blueprint_nash_conv_bb_sum'] += certificate['blueprint_nash_conv_bb']
            if certificate['search_nash_conv_bb'] > certificate['blueprint_nash_conv_bb'] + config.river_certificate_tolerance_bb:
                self._stats['river_rejected_nash_conv'] += 1
                return blueprint, False
        learned = solver.root_policy()
        actions = solver.actions
        weight = config.late_max_mixture * stats['iterations'] / (stats['iterations'] + config.late_prior_iterations)
        rows = {index: normalise({a: (1 - weight) * p + weight *
                                 (float(learned[index, actions.index(a)]) if a in actions else 0.)
                                 for a, p in prior.items()}) for index, prior in blueprint.items()}
        self._stats['late_mixture_sum'] += weight
        self._stats['late_board_samples'] += stats.get('turn_distinct_boards', 0)
        self._stats['late_all_hand_root_updates'] += stats['iterations'] * len(blueprint)
        return rows, True
