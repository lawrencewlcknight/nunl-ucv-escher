"""Sampled-profile public-belief search around a frozen P368 checkpoint.

A complete solver iteration is sampled once per betting round. Its policies
for BOTH seats are retained through that round, including hypothetical own
holdings. Observations update those factors; they are not interpreted using a
fixed blueprint opponent. This implements the CFR-D deployment construction
in ReBeL section 6, with empirical approximation/support gates, not a claim of
full-game equilibrium safety. Unsupported observations disable search for the
rest of the hand rather than fabricate a posterior.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import time

import numpy as np

from .advanced_search import finalization_reserve
from .modicum import (BlueprintOracle, HANDS, HAND_ARRAY, HAND_INDEX,
                      native_from_code, normalise, public_context)
from .persistent_search import native_probabilities
from .portfolio_range_search import BlockerKernel
from .range_search import RangeSearchLimit
from .search_cfr import SearchBudgetExpired


REBEL_SEARCH_REVISION = 1


@dataclass(frozen=True)
class RebelSearchConfig:
    seed: int = 20261211
    max_decision_seconds: float = 30.
    threads: int = 4
    iterations: int = 1024
    min_iterations: int = 64
    max_raises: int = 2
    max_nodes: int = 4096
    warm_start_weight: float = 15.
    policy_cache_size: int = 100000

    def __post_init__(self):
        for key in ('threads', 'iterations', 'min_iterations', 'max_raises',
                    'max_nodes', 'policy_cache_size'):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(key + ' must be a positive integer')
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError('seed must be a nonnegative integer')
        if self.iterations < self.min_iterations:
            raise ValueError('Iteration budget is below the acceptance minimum')
        if (not math.isfinite(self.max_decision_seconds) or self.max_decision_seconds <= 0
                or not math.isfinite(self.warm_start_weight) or self.warm_start_weight < 0):
            raise ValueError('Invalid search time or warm start weight')


class UnsupportedBelief(RangeSearchLimit):
    """No validated continuation is available for this public observation."""


class RebelSearchPolicy:
    def __init__(self, game, blueprint, artifacts, *, seed=None, config=None):
        self.game, self.blueprint, self.artifacts = game, blueprint, artifacts
        self.config = config or RebelSearchConfig()
        self.rng = np.random.default_rng(self.config.seed if seed is None else seed)
        self._stats = Counter()
        self.reset_hand()

    def reset_hand(self):
        self.oracle = BlueprintOracle(self.blueprint, self.config.policy_cache_size)
        self.hero, self.hand, self.last_history = None, None, ()
        self.profiles, self.round_roots, self.own_commitments = {}, {}, {}
        self.disabled = False
        self.last_rows = None

    def close(self):
        pass

    def diagnostics(self):
        return dict(self._stats)

    @staticmethod
    def _normalise_reach(reach, board):
        kernel = BlockerKernel(board)
        reach = np.asarray(reach, dtype=float) * kernel.valid
        masses = reach.sum(axis=1)
        if (masses <= 0).any() or not np.isfinite(reach).all():
            raise UnsupportedBelief('Observed action has zero sampled-profile support')
        reach /= masses[:, None]
        if reach[0] @ kernel.compatible_mass(reach[1]) <= 1e-15:
            raise UnsupportedBelief('Observed public path has no compatible private deals')
        return reach

    @staticmethod
    def _observed_actions(state, view):
        """Add already observed native amounts before choosing a new profile.

        The probe contains public observations only. It never anticipates an
        opponent action not present in the supplied DecisionView.
        """
        probe, required = state.clone(), {}
        for code in view.public_history[len(probe._public_history):]:
            if code == 0 or probe.is_terminal() or probe.is_chance_node():
                break
            context = public_context(probe.decision_view())
            action = native_from_code(code)
            required.setdefault(context, set()).add(action)
            probe.apply_native_action(action)
        return required

    def _solve_round(self, state, reach, view, deadline):
        from .rebel_belief import PBS
        from .rebel_range_search import ReBeLRangeSearch
        root = public_context(state.decision_view())
        if root in self.round_roots:
            raise UnsupportedBelief('Observed action left the retained betting tree')
        pbs = PBS.from_state(state, reach)
        check = getattr(self.artifacts, 'check_support', None)
        if check is not None:
            check(pbs)
        solve_deadline = deadline - finalization_reserve(self.config.max_decision_seconds)
        self._stats['search_attempts'] += 1
        solver = ReBeLRangeSearch(self.game, state, reach, self.artifacts,
            policy_initializer=self.artifacts, seed=int(self.rng.integers(2**63)),
            max_raises=self.config.max_raises, max_nodes=self.config.max_nodes,
            deadline=solve_deadline, warm_start_weight=self.config.warm_start_weight,
            required_actions=self._observed_actions(state, view), threads=self.config.threads)
        try:
            stats = solver.advance(self.config.iterations, deadline=solve_deadline)
            count = stats['iterations']
            self._stats['completed_full_range_iterations'] += count
            self._stats['stop_' + stats.get('stopped_reason', 'unknown')] += 1
            if count < self.config.min_iterations:
                raise UnsupportedBelief('Insufficient completed full-range search iterations')
            # This is intentionally not solver.policies(sampled=False). A
            # single sampled iteration determines play AND subsequent beliefs.
            selected = solver.policies(sampled=True)
            if root not in selected or not selected:
                raise UnsupportedBelief('No completed sampled strategy profile')
            copied = {}
            for context, (actions, rows) in selected.items():
                if context in self.profiles:
                    raise ValueError('Cannot overwrite a previously selected strategy')
                matrix = np.array(rows, dtype=float, copy=True)
                if (matrix.shape != (len(HANDS), len(actions))
                        or not np.isfinite(matrix).all() or (matrix < 0).any()):
                    raise ValueError('Invalid sampled all-hand strategy')
                matrix.flags.writeable = False
                copied[context] = (tuple(actions), matrix)
            if time.monotonic() >= deadline:
                raise SearchBudgetExpired()
            self.profiles.update(copied)
            self.round_roots[root] = int(solver.sampled_iteration)
            self._stats['sampled_profiles'] += 1
            self._stats['sampled_iteration_sum'] += int(solver.sampled_iteration)
            self._stats[f'street_{state.decision_view().street}_solved_rounds'] += 1
        finally:
            solver.close()

    def _rows(self, view, deadline):
        # Reconstruct with dummy holdings independent of the live private hand.
        # Excluding the observed board keeps all replayed chance actions legal.
        dummy = [c for c in range(52) if c not in view.board_cards][:4]
        state = self.game.new_initial_state()
        for card in dummy:
            state.apply_native_action(card)
        reach = np.ones((2, len(HANDS)), dtype=float)
        cursor, public_card = 4, 0
        while True:
            if time.monotonic() >= deadline:
                raise SearchBudgetExpired()
            if state.is_terminal():
                raise ValueError('Observation history continues after termination')
            if state.is_chance_node():
                if cursor >= len(view.public_history) or view.public_history[cursor] != 0:
                    raise ValueError('Missing public chance observation')
                if public_card >= len(view.board_cards):
                    raise ValueError('Missing observed public card')
                card = view.board_cards[public_card]
                state.apply_native_action(int(card))
                reach[:, np.any(HAND_ARRAY == card, axis=1)] = 0.
                public_card += 1
                cursor += 1
                continue
            reach = self._normalise_reach(reach, state._cards[4:])
            context = public_context(state.decision_view())
            if context not in self.profiles:
                # A new root is legitimate only at the start of a betting
                # round. Missing descendants after sampling trigger fallback.
                if cursor > 4 and view.public_history[cursor-1] != 0:
                    raise UnsupportedBelief('Off-tree observation after profile commitment')
                self._solve_round(state, reach, view, deadline)
            actions, rows = self.profiles[context]
            if cursor == len(view.public_history):
                if context != public_context(view):
                    raise ValueError('Replayed public context differs from live observation')
                self.last_reach = reach.copy()
                return actions, rows
            action = native_from_code(view.public_history[cursor])
            if action not in actions:
                raise UnsupportedBelief('Off-tree observation after profile commitment')
            actor = state.current_player()
            reach[actor] *= rows[:, actions.index(action)]
            self._stats['sampled_profile_likelihood_updates'] += 1
            state.apply_native_action(action)
            cursor += 1

    def native_action_probabilities(self, state, *, decision_deadline=None):
        return self.native_action_probabilities_from_view(state.decision_view(),
            decision_deadline=decision_deadline)

    def native_action_probabilities_from_view(self, view, *, decision_deadline=None):
        if view.actor != view.player:
            raise ValueError('Search requires the acting player observation')
        if decision_deadline is not None and not math.isfinite(decision_deadline):
            raise ValueError('Invalid decision deadline')
        hand = tuple(sorted(view.hole_cards))
        if self.hero is not None and (self.hero != view.actor or self.hand != hand
                or view.public_history[:len(self.last_history)] != self.last_history):
            self.reset_hand()
        self.hero, self.hand = view.actor, hand
        start = time.monotonic()
        deadline = min(start + self.config.max_decision_seconds,
                       math.inf if decision_deadline is None else decision_deadline)
        self._stats['decisions'] += 1
        self._stats[f'street_{view.street}_decisions'] += 1
        fallback = native_probabilities(view, self.oracle.probabilities(view))
        result, selected = fallback, None
        if not self.disabled:
            try:
                actions, rows = self._rows(view, deadline)
                result = normalise(dict(zip(actions, rows[HAND_INDEX[hand]])))
                if time.monotonic() >= deadline:
                    raise SearchBudgetExpired()
                selected = (actions, rows)
            except SearchBudgetExpired:
                self.disabled = True
                self._stats['fallback_time_limit'] += 1
            except RangeSearchLimit as exc:
                self.disabled = True
                self._stats['fallback_unsupported_or_immature'] += 1
                self.last_fallback_reason = str(exc)
        if selected is None:
            result = fallback
        context = public_context(view)
        previous = self.own_commitments.get(context)
        if previous is not None and previous != result:
            raise ValueError('Cannot change an already committed live policy')
        if previous is None:
            self.own_commitments[context] = dict(result)
            if selected is not None and time.monotonic() >= deadline:
                # This current action has not been observed. Return and retain
                # the actual fallback if final commitment consumed the reserve.
                # Disable future search rather than use stale sampled beliefs.
                selected, result, self.disabled = None, fallback, True
                self.own_commitments[context] = dict(result)
                self._stats['fallback_finalization_time_limit'] += 1
        if selected is None:
            self._stats['fallback_decisions'] += 1
        else:
            self._stats['searched_decisions'] += 1
            self._stats[f'street_{view.street}_searched'] += 1
        self.last_rows, self.last_history = selected, view.public_history
        self._stats['decision_seconds'] += time.monotonic() - start
        return result
