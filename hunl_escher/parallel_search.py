"""Compute-focused advanced-search candidate with the original strategic game.

Only the terminal solver and equivalent neural batching change. In particular,
this does not enable persistent round-root solving, new bets, learned values,
early-street search, or speculative range commitments.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from .advanced_search import AdvancedSearchConfig, finalization_reserve
from .modicum import (BlueprintOracle, HANDS, HAND_ARRAY, information_key,
                      normalise, public_context)
from .range_search import HandKernel, RangeSearchLimit
from .slumbot_search_policy import SlumbotCommittedBeliefs, SlumbotSearchPolicy


PARALLEL_SEARCH_REVISION = 1


@dataclass(frozen=True)
class ParallelSearchConfig(AdvancedSearchConfig):
    solver_threads: int = 16
    batch_size: int = 1
    max_memory_bytes: int = 16 * 1024 ** 3
    late_iterations: int = 65536
    late_max_nodes: int = 2147483647

    def __post_init__(self):
        super().__post_init__()
        if self.early_search_enabled:
            raise ValueError('This comparison retains P368 on preflop and flop')
        for name in ('solver_threads', 'batch_size', 'max_memory_bytes'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.solver_threads > 256 or self.batch_size > 48:
            raise ValueError('At most 256 solver threads and 48 public cards per batch are supported')


def _cache_bytes(value, seen=None):
    """Retained numeric cache bytes; shared objects are counted only once."""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return 0
    seen.add(id(value))
    if isinstance(value, np.ndarray):
        return value.nbytes
    if hasattr(value, 'element_size') and hasattr(value, 'numel'):
        return value.element_size() * value.numel()
    if isinstance(value, dict):
        return sum(_cache_bytes(v, seen) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_cache_bytes(v, seen) for v in value)
    if isinstance(value, HandKernel):
        return _cache_bytes(vars(value), seen)
    return 0


class ParallelBlueprintOracle(BlueprintOracle):
    """Exactly factor the frozen v5 network on large late-street range queries.

The tested numerical helper is shared with the persistent solver, but none of
that solver's game or warm-start logic is used. Single-hand and unsupported
model queries use the original implementation. Cache keys contain no opponent
private cards, and full compatible ranges are cached (never partial subsets).
"""
    def __init__(self, blueprint, capacity, shared_cache, *, cache_bytes=128 * 1024 ** 2):
        super().__init__(blueprint, capacity)
        self.shared_cache = shared_cache
        self.cache_bytes = cache_bytes
        self.oracle = self  # Numerical helper's original oracle interface.
        self.shared_cache.setdefault('kernels', {})
        self.shared_cache.setdefault('neural_public_boards', {})

    def _check(self):
        self.check_budget()

    def _kernel(self, board):
        self.check_budget()
        key = tuple(board)
        cache = self.shared_cache.setdefault('kernels', {})
        if key not in cache:
            cache[key] = HandKernel(key)
        return cache[key]

    def many(self, views):
        views = list(views)
        groups = {}
        for view in views:
            if len(view.board_cards) >= 4 and information_key(view) not in self.cache:
                groups.setdefault(public_context(view), []).append(view)
        # The normal oracle collects rows before eviction. A full range fits
        # here; small user-configured caches retain that original path.
        if self.capacity >= len(HANDS):
            from .persistent_range_search import PersistentRangeSearch
            for group in groups.values():
                if len(group) < 128:
                    continue
                self.check_budget()
                if _cache_bytes(self.shared_cache) >= self.cache_bytes:
                    self.shared_cache.setdefault('neural_public_boards', {}).clear()
                    self.shared_cache.setdefault('kernels', {}).clear()
                view = group[0]
                indices = np.flatnonzero(~np.isin(HAND_ARRAY, view.board_cards).any(axis=1))
                predictions = PersistentRangeSearch._factored_blueprint(self, view, indices)
                if predictions is None:
                    continue
                self.check_budget()
                lookup = {int(index): row for index, row in zip(indices, predictions)}
                from .modicum import HAND_INDEX
                for item in group:
                    index = HAND_INDEX[tuple(sorted(item.hole_cards))]
                    row = lookup[index]
                    self.cache[information_key(item)] = normalise({
                        a: float(row[a]) for a, legal in enumerate(item.legal_mask) if legal})
        return super().many(views)


class ParallelSearchPolicy(SlumbotSearchPolicy):
    """Same observation/commit boundary as the corrected advanced control."""
    def __init__(self, game, blueprint, config=None):
        self.shared_cache = {}
        self._decision_started = None
        self._late_finished = None
        super().__init__(game, blueprint, config or ParallelSearchConfig())

    def reset_hand(self):
        super().reset_hand()
        self.shared_cache = {}
        self.oracle = ParallelBlueprintOracle(self.blueprint, self.config.policy_cache_size,
                                             self.shared_cache,
                                             cache_bytes=min(128 * 1024 ** 2,
                                                             self.config.max_memory_bytes // 8))
        self.beliefs = SlumbotCommittedBeliefs(self.game, self.oracle, self.config.range_floor)

    def close(self):
        self.shared_cache.clear()
        self.oracle.cache.clear()

    def action_probabilities_from_view(self, view, *, decision_deadline=None):
        self._decision_started, self._late_finished = time.monotonic(), None
        try:
            return super().action_probabilities_from_view(view, decision_deadline=decision_deadline)
        finally:
            if self._late_finished is not None:
                self._stats['parallel_finalization_seconds'] += time.monotonic() - self._late_finished
            else:
                self._stats['parallel_preprocessing_seconds'] += time.monotonic() - self._decision_started

    def _make_range_search(self, street, *args, **kwargs):
        """Select a backend without duplicating the admission/commit boundary."""
        from .parallel_range_search import ParallelRangeSearch
        return ParallelRangeSearch(*args, **kwargs)

    def _record_range_diagnostics(self, view, diagnostics):
        """Optional per-decision diagnostics; default control is unchanged."""

    def _advance_range_search(self, solver, view, blueprint, deadline):
        return solver.advance(self.config.late_iterations, deadline=deadline)

    def _river_admission_certificate(self, solver, deadline):
        return solver.river_certificate(deadline=deadline)

    def _mixed_root_rows(self, solver, blueprint, iterations):
        learned, actions = solver.root_policy(), solver.actions
        weight = self.config.late_max_mixture * iterations / (iterations + self.config.late_prior_iterations)
        rows = {index: normalise({a: (1 - weight) * p + weight *
                    (float(learned[index, actions.index(a)]) if a in actions else 0.)
                    for a, p in prior.items()}) for index, prior in blueprint.items()}
        return rows, weight

    def _late(self, view, public, reach, blueprint, deadline):
        config = self.config
        if self._decision_started is not None:
            self._stats['parallel_preprocessing_seconds'] += time.monotonic() - self._decision_started
        solver, prepared = None, time.monotonic()
        try:
            # Reserve finalisation before construction too. Expensive setup is
            # part of the same allowance, not a fresh solver-only clock.
            finish_reserve = finalization_reserve(max(0., deadline - prepared))
            solver = self._make_range_search(
                view.street, self.game, public, reach, self.oracle,
                seed=self.rng.getrandbits(64), max_raises=config.late_max_raises,
                max_nodes=config.late_max_nodes, average_delay=config.late_average_delay,
                deadline=deadline - finish_reserve, future_initialization='uniform',
                threads=config.solver_threads, batch_size=config.batch_size,
                max_memory_bytes=config.max_memory_bytes, shared_cache=self.shared_cache)
            self._stats['parallel_construction_seconds'] += time.monotonic() - prepared
            remaining = max(0., deadline - time.monotonic())
            certificate_reserve = min(1., remaining * .1) if view.street == 3 else 0.
            solve_started = time.monotonic()
            stats = self._advance_range_search(solver, view, blueprint,
                deadline=deadline - certificate_reserve - finish_reserve)
            self._stats['parallel_solve_seconds'] += time.monotonic() - solve_started
            self._stats['late_completed_iterations'] += stats['iterations']
            self._stats['late_stop_' + stats['stopped_reason']] += 1
            for key in ('public_samples', 'public_card_evaluations', 'aborted_batches'):
                self._stats['parallel_' + key] += stats.get(key, 0)
            if stats['stopped_reason'] == 'nonfinite_update':
                self._stats['late_rejected_nonfinite'] += 1
                return blueprint, False
            minimum = max(config.late_min_iterations, config.turn_min_iterations) if view.street == 2 else config.late_min_iterations
            if stats['iterations'] < minimum:
                self._stats['late_rejected_iterations'] += 1
                return blueprint, False
            counts = list(stats.get('turn_board_counts', {}).values())
            if view.street == 2 and (stats.get('turn_distinct_boards', 0) < config.late_min_board_samples
                    or not counts or min(counts) < config.turn_min_updates_per_board):
                self._stats['late_rejected_board_coverage'] += 1
                return blueprint, False
            if view.street == 3:
                certificate_started = time.monotonic()
                certificate = self._river_admission_certificate(solver, deadline=deadline - finish_reserve)
                self._stats['parallel_certificate_seconds'] += time.monotonic() - certificate_started
                if certificate is None:
                    self._stats['river_rejected_certificate_timeout'] += 1
                    return blueprint, False
                self._stats['river_certificate_count'] += 1
                self._stats['river_search_nash_conv_bb_sum'] += certificate['search_nash_conv_bb']
                self._stats['river_blueprint_nash_conv_bb_sum'] += certificate['blueprint_nash_conv_bb']
                if certificate['search_nash_conv_bb'] > certificate['blueprint_nash_conv_bb'] + config.river_certificate_tolerance_bb:
                    self._stats['river_rejected_nash_conv'] += 1
                    return blueprint, False
            # Count completed update rounds, never public-card evaluations.
            rows, weight = self._mixed_root_rows(solver, blueprint, stats['iterations'])
            self._stats['late_mixture_sum'] += weight
            self._stats['late_board_samples'] += stats.get('turn_distinct_boards', 0)
            self._stats['late_all_hand_root_updates'] += stats['iterations'] * len(blueprint)
            return rows, True
        except RangeSearchLimit as exc:
            self._stats['late_stop_structural_limit'] += 1
            if 'max_memory_bytes' in str(exc):
                self._stats['parallel_memory_limit_fallbacks'] += 1
            return blueprint, False
        finally:
            if solver is not None:
                try:
                    diagnostics = solver.diagnostics() if hasattr(solver, 'diagnostics') else {}
                    self._record_range_diagnostics(view, diagnostics)
                    for key, value in diagnostics.items():
                        # Configuration is already recorded verbatim. Adding
                        # per-solve means/minima or configured thread counts
                        # across hands would manufacture misleading metrics.
                        if key in ('threads_per_decision', 'batch_size', 'chunk_size', 'average_delay',
                                   'chance_importance', 'root_private_hands',
                                   'turn_board_min_sweeps', 'turn_board_mean_sweeps',
                                   'turn_board_median_sweeps', 'turn_board_max_sweeps'):
                            continue
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            name = 'parallel_backend_' + key
                            if 'peak' in key or 'bytes' in key:
                                self._stats[name] = max(self._stats[name], value)
                            else:
                                self._stats[name] += value
                finally:
                    solver.close()
            self._late_finished = time.monotonic()
