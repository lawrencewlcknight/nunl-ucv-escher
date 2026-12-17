"""Opponent-only likelihood tempering around the unchanged compiled search.

This is a misspecification hypothesis, not a calibrated opponent model or a
search-safety guarantee. Transform the complete legal action distribution for
each possible opponent holding, then select/interpolate the observed action.
Own committed strategies, public chip amounts and card compatibility remain
exact. No actual opponent cards, or hero-card-conditioned opponent queries,
enter the likelihood model.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import math
import time

import numpy as np

from .advanced_slumbot import AdvancedSearchAgent, DecisionTimings
from .game import load_hunl_game
from .modicum import HANDS, HAND_ARRAY, public_context
from .parallel_search import ParallelSearchConfig, ParallelSearchPolicy
from .play import Agent
from .slumbot_search_policy import SlumbotCommittedBeliefs


ROBUST_RANGE_REVISION = 1
OPPONENT_TEMPERATURE = 1.5
OPPONENT_SMOOTHING = .02


def transform_policy(probabilities, legal_mask, *, temperature=OPPONENT_TEMPERATURE,
                     smoothing=OPPONENT_SMOOTHING):
    """Pure complete-row transformation; illegal actions never receive mass."""
    if (isinstance(temperature, bool) or not math.isfinite(temperature) or temperature <= 0
            or isinstance(smoothing, bool) or not math.isfinite(smoothing) or not 0 <= smoothing < 1):
        raise ValueError('Invalid opponent temperature or smoothing')
    legal = [a for a, allowed in enumerate(legal_mask) if allowed]
    if not legal:
        raise ValueError('Opponent action model requires legal actions')
    values = np.asarray([probabilities.get(a, 0.) for a in legal], dtype=np.float64)
    total = values.sum()
    if not np.isfinite(values).all() or np.any(values < 0) or total <= 0:
        raise ValueError('Invalid legal opponent blueprint distribution')
    values /= total
    values **= 1. / temperature
    if not np.isfinite(values).all() or values.sum() <= 0:
        raise ValueError('Opponent temperature produced an invalid distribution')
    values /= values.sum()
    values = (1. - smoothing) * values + smoothing / len(legal)
    return dict(zip(legal, map(float, values)))


class RobustRangeCommittedBeliefs(SlumbotCommittedBeliefs):
    """Immutable opponent rows; exact delegation for known own decisions.

    Setting temperature=1 and smoothing=floor delegates to the existing
    implementation bit-for-bit, including its off-menu interpolation. This
    supports an identity check, not another arm in the scored experiment.
    """

    def __init__(self, game, oracle, floor, *, temperature=OPPONENT_TEMPERATURE,
                 smoothing=OPPONENT_SMOOTHING):
        if (isinstance(temperature, bool) or not math.isfinite(temperature)
                or temperature <= 0):
            raise ValueError('Opponent temperature must be finite and positive')
        if (isinstance(smoothing, bool) or not math.isfinite(smoothing)
                or not 0 <= smoothing < 1):
            raise ValueError('Opponent smoothing must be finite and in [0, 1)')
        super().__init__(game, oracle, floor)
        self.temperature, self.smoothing = float(temperature), float(smoothing)
        self._opponent_rows = {}
        self._control_rows = {}
        self._range_stats = Counter()
        self._robust_events = set()
        self._likelihood_depth = 0
        self._diagnostic_control_reach = None
        self.last_range_diagnostics = None

    def diagnostics(self):
        result = Counter(super().diagnostics())
        result.update(self._range_stats)
        return dict(result)

    def _speculative_at(self, view):
        # The generic observation replay asks for a snapshot at uncommitted
        # contexts. A fixed blueprint, never a speculative future solve, is
        # the sole fallback for this opponent model.
        return self._freeze({})

    def _rows(self, view):
        context = public_context(view)
        if context in self._opponent_rows:
            return self._opponent_rows[context]
        started = time.monotonic()
        self.oracle.check_budget()
        legal = np.flatnonzero(view.legal_mask)
        if not len(legal):
            raise ValueError('Opponent action model requires legal actions')
        valid = ~np.isin(HAND_ARRAY, view.board_cards).any(axis=1)
        indices = np.flatnonzero(valid)
        snapshot = self.observed_policies.get(context)
        if snapshot is None:
            snapshot = self.committed_policies.get(context)
        if snapshot is None:
            # Unlike the generic PublicBeliefs implementation, this model
            # deliberately never consults speculative search policies.
            snapshot = {}
        missing = [i for i in indices if HANDS[i] not in snapshot]
        predictions = self.oracle.many([replace(view, hole_cards=HANDS[i]) for i in missing])
        fallbacks = dict(zip(missing, predictions))
        base = np.empty((len(indices), len(legal)), dtype=np.float64)
        for row, index in enumerate(indices):
            if row % 128 == 0:
                self.oracle.check_budget()
            policy = snapshot.get(HANDS[index])
            if policy is None:
                policy = fallbacks[index]
            base[row] = [policy.get(int(action), 0.) for action in legal]
        mass = base.sum(axis=1, keepdims=True)
        if not np.isfinite(base).all() or np.any(base < 0) or np.any(mass <= 0):
            raise ValueError('Invalid legal opponent blueprint distribution')
        base /= mass
        tempered = np.power(base, 1. / self.temperature)
        tempered /= tempered.sum(axis=1, keepdims=True)
        robust = (1. - self.smoothing) * tempered + self.smoothing / len(legal)
        control = (1. - self.floor) * base + self.floor / len(legal)
        rows = np.zeros((len(HANDS), len(view.legal_mask)), dtype=np.float64)
        rows[np.ix_(indices, legal)] = robust
        rows.flags.writeable = False
        control_rows = np.zeros_like(rows)
        control_rows[np.ix_(indices, legal)] = control
        control_rows.flags.writeable = False
        # Commit the cache and diagnostics together, only after the complete
        # transformation has passed its budget and finite-value checks.
        if not np.isfinite(rows).all():
            raise ValueError('Nonfinite robust opponent likelihood')
        self.oracle.check_budget()
        elapsed = time.monotonic() - started
        safe_log = lambda x: np.log(np.maximum(x, np.finfo(np.float64).tiny))
        self._opponent_rows[context] = rows
        self._control_rows[context] = control_rows
        self._range_stats.update(dict(
            robust_range_contexts=1, robust_range_rows=len(indices),
            robust_range_blueprint_rows_requested=len(missing),
            robust_range_transform_seconds=elapsed,
            robust_range_total_variation_sum=float(.5 * np.abs(robust - control).sum()),
            robust_range_tempering_tv_sum=float(.5 * np.abs(tempered - base).sum()),
            robust_range_smoothing_tv_sum=float(.5 * np.abs(robust - tempered).sum()),
            robust_range_control_entropy_sum=float(-(control * safe_log(control)).sum()),
            robust_range_candidate_entropy_sum=float(-(robust * safe_log(robust)).sum())))
        return rows

    def _baseline_likelihood(self, view, native, actual):
        context = public_context(view)
        if (context in self.own_contexts or
                (self.temperature == 1. and self.smoothing == self.floor)):
            return actual
        rows = self._control_rows[context]
        if native in view.native_actions:
            return rows[:, view.native_actions.index(native)]
        raises = sorted({amount for amount, legal in zip(view.native_actions, view.legal_mask)
                         if legal and amount is not None and amount >= 2})
        if native < raises[0] or native > raises[-1]:
            nearest = raises[0] if native < raises[0] else raises[-1]
            return rows[:, view.native_actions.index(nearest)]
        lower = max(amount for amount in raises if amount < native)
        upper = min(amount for amount in raises if amount > native)
        price = max(view.contributions)
        coordinate = lambda amount: math.log1p((amount - price) / view.pot)
        low, high, observed = map(coordinate, (lower, upper, native))
        weight = min(1., max(0., (observed - low) / (high - low)))
        return ((1. - weight) * rows[:, view.native_actions.index(lower)]
                + weight * rows[:, view.native_actions.index(upper)])

    def likelihood(self, view, native):
        outer = self._likelihood_depth == 0
        self._likelihood_depth += 1
        try:
            values = self._likelihood(view, native)
        finally:
            self._likelihood_depth -= 1
        if outer and self._diagnostic_control_reach is not None:
            reach = self._diagnostic_control_reach[view.actor]
            reach *= self._baseline_likelihood(view, native, values)
            total = reach.sum()
            if total <= 0 or not math.isfinite(total):
                raise ValueError('Invalid diagnostic control reach')
            reach /= total
        return values

    def _likelihood(self, view, native):
        if type(native) is not int:
            raise ValueError('Observed native action must be an integer')
        context = public_context(view)
        if (context in self.own_contexts or
                (self.temperature == 1. and self.smoothing == self.floor)):
            return super().likelihood(view, native)
        key = context, native
        if key in self.likelihood_cache:
            return self.likelihood_cache[key]
        if native in view.native_actions:
            action = view.native_actions.index(native)
            if not view.legal_mask[action]:
                raise ValueError('Observed opponent action is not legal')
            # Copy the strided column so callers cannot reach and mutate the
            # complete cached row matrix through this array's base pointer.
            values = self._rows(view)[:, action].copy()
            kind = None
        else:
            if native < 2:
                raise ValueError('Only off-menu opponent raises may be translated')
            raises = sorted({amount for amount, legal in zip(view.native_actions, view.legal_mask)
                             if legal and amount is not None and amount >= 2})
            if not raises:
                raise ValueError('Off-menu opponent raise has no legal raise model')
            if (view.min_raise_to is None or view.max_raise_to is None
                    or not view.min_raise_to <= native <= view.max_raise_to):
                raise ValueError('Off-menu opponent raise is outside legal bounds')
            if view.pot <= 0:
                raise ValueError('Opponent raise model requires a positive public pot')
            if native < raises[0] or native > raises[-1]:
                nearest = raises[0] if native < raises[0] else raises[-1]
                values = self.likelihood(view, nearest)
                kind = 'opponent_off_menu_clamps'
            else:
                lower = max(amount for amount in raises if amount < native)
                upper = min(amount for amount in raises if amount > native)
                price = max(view.contributions)
                coordinate = lambda amount: math.log1p((amount - price) / view.pot)
                low, high, actual = map(coordinate, (lower, upper, native))
                weight = min(1., max(0., (actual - low) / (high - low)))
                values = ((1. - weight) * self.likelihood(view, lower)
                          + weight * self.likelihood(view, upper))
                kind = 'opponent_off_menu_interpolations'
        values.flags.writeable = False
        self.likelihood_cache[key] = values
        if kind is not None and key not in self._translated_events:
            self._translated_events.add(key)
            self.off_menu_actions += 1
            self._translation_stats['opponent_off_menu_likelihood_events'] += 1
            self._translation_stats[kind] += 1
        if key not in self._robust_events:
            self._robust_events.add(key)
            self._range_stats['robust_range_likelihood_events'] += 1
        return values

    def at(self, view, stop=None):
        started = time.monotonic()
        self._diagnostic_control_reach = np.ones((2, len(HANDS)), dtype=np.float64)
        try:
            state, reach = super().at(view, stop)
            control = self._diagnostic_control_reach
            # Final conditioning is equivalent to removing each public card
            # when dealt; intermediate normalization differs only by a scalar.
            blocked = np.isin(HAND_ARRAY, state._cards[4:]).any(axis=1)
            control[:, blocked] = 0
            control /= control.sum(axis=1, keepdims=True)
            posterior = reach / reach.sum(axis=1, keepdims=True)
            actor, opponent = view.player, 1 - view.player
            entropy = lambda p: float(-(p[p > 0] * np.log(p[p > 0])).sum())
            values = dict(
                robust_range_posterior_queries=1,
                robust_range_posterior_seconds=time.monotonic() - started,
                robust_range_opponent_posterior_tv_sum=float(.5 * np.abs(posterior[opponent] - control[opponent]).sum()),
                robust_range_own_posterior_tv_sum=float(.5 * np.abs(posterior[actor] - control[actor]).sum()),
                robust_range_opponent_control_entropy_sum=entropy(control[opponent]),
                robust_range_opponent_candidate_entropy_sum=entropy(posterior[opponent]),
                robust_range_opponent_control_effective_support_sum=float(1. / np.square(control[opponent]).sum()),
                robust_range_opponent_candidate_effective_support_sum=float(1. / np.square(posterior[opponent]).sum()),
                robust_range_opponent_control_support_sum=int(np.count_nonzero(control[opponent])),
                robust_range_opponent_candidate_support_sum=int(np.count_nonzero(posterior[opponent])))
            self.last_range_diagnostics = dict(values)
            self._range_stats.update(values)
            return state, reach
        finally:
            self._diagnostic_control_reach = None


class RobustRangeSearchPolicy(ParallelSearchPolicy):
    """Only opponent inference changes; parent solver and own commits remain."""

    def __init__(self, game, blueprint, config=None, *,
                 temperature=OPPONENT_TEMPERATURE, smoothing=OPPONENT_SMOOTHING):
        self.opponent_temperature, self.opponent_smoothing = temperature, smoothing
        super().__init__(game, blueprint, config)

    def reset_hand(self):
        # ParallelSearchPolicy installs its factored oracle after the Slumbot
        # parent reset. Replace beliefs only after that final oracle exists.
        super().reset_hand()
        self.beliefs = RobustRangeCommittedBeliefs(
            self.game, self.oracle, self.config.range_floor,
            temperature=self.opponent_temperature, smoothing=self.opponent_smoothing)


class RobustRangeAgent(AdvancedSearchAgent):
    """Matched 60-second choose boundary and 75-second unsent-action guard."""

    def __init__(self, kind='checkpoint', *, checkpoint=None, seed=None, deadline=None,
                 arm='candidate', search_seconds=60., decision_limit_seconds=75.):
        from .robust_range_config import (ACTION_SEED, DECISION_LIMIT_SECONDS,
            DECISION_SOFT_LIMIT_SECONDS, search_configuration)
        if kind != 'checkpoint' or arm not in ('candidate', 'control'):
            raise ValueError('Robust-range Slumbot requires a frozen checkpoint and fixed arm')
        if search_seconds != DECISION_SOFT_LIMIT_SECONDS or decision_limit_seconds != DECISION_LIMIT_SECONDS:
            raise ValueError('Robust-range Slumbot requires 60-second search and 75-second guard')
        self.arm = arm
        Agent.__init__(self, kind, checkpoint=checkpoint, seed=ACTION_SEED if seed is None else seed)
        cls = RobustRangeSearchPolicy if arm == 'candidate' else ParallelSearchPolicy
        self.policy = cls(load_hunl_game(self.action_menu), self.policy,
                          ParallelSearchConfig(**search_configuration()))
        self.search_seconds = search_seconds
        self.decision_limit_seconds = decision_limit_seconds
        self.deadline = deadline
        self.on_decision = None
        self._decision_timings = DecisionTimings(decision_limit_seconds)
        self._hand_timings = DecisionTimings(decision_limit_seconds)

    def choose(self, view):
        cpu_started, callback = time.process_time(), self.on_decision

        def measured(record):
            cpu = max(0., time.process_time() - cpu_started)
            elapsed = record['elapsed_seconds']
            if callback is not None:
                callback(dict(record, cpu_seconds=cpu,
                    effective_cores=cpu / elapsed if elapsed > 0 else None))

        self.on_decision = measured
        try:
            return super().choose(view)
        finally:
            self.on_decision = callback

    def close(self):
        self.policy.close()
