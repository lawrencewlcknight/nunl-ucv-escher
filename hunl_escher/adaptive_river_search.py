"""Adaptive river stopping with identical, fully budgeted turn search.

Stopping uses a diagnostic full-legal-root river game, including the actual
blueprint mixture. Training still uses the original restricted tree. Certificate
checks and progress snapshots consume the same decision allowance as learning.
Neither private cards nor match outcomes determine the stopping rule.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import math
import time

import numpy as np

from .parallel_search import ParallelSearchConfig, ParallelSearchPolicy
from .range_search import RangeSearchLimit
from .search_cfr import SearchBudgetExpired

ADAPTIVE_RIVER_REVISION = 1
CHECK_MAX_SECONDS = 5.


@dataclass(frozen=True)
class AdaptiveRiverSearchConfig(ParallelSearchConfig):
    adaptive_enabled: bool = True
    river_first_check: int = 1024
    river_check_growth: int = 2
    river_stability_checks: int = 2
    river_max_nash_conv_bb: float = .01
    river_max_root_tv: float = .01
    turn_probe_seconds: tuple = (10., 20., 40.)

    def __post_init__(self):
        super().__post_init__()
        if type(self.adaptive_enabled) is not bool:
            raise ValueError('adaptive_enabled must be boolean')
        for name in ('river_first_check', 'river_check_growth', 'river_stability_checks'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.river_check_growth < 2:
            raise ValueError('river_check_growth must be at least two')
        for name in ('river_max_nash_conv_bb', 'river_max_root_tv'):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if self.river_max_root_tv > 1:
            raise ValueError('river_max_root_tv must not exceed one')
        if not isinstance(self.turn_probe_seconds, (tuple, list)):
            raise ValueError('turn_probe_seconds must be an ordered sequence')
        previous = 0.
        for value in self.turn_probe_seconds:
            if isinstance(value, bool) or not math.isfinite(value) or value <= previous:
                raise ValueError('Turn probe times must be finite, positive and increasing')
            previous = value
        object.__setattr__(self, 'turn_probe_seconds', tuple(self.turn_probe_seconds))
        if self.batch_size != 1:
            raise ValueError('Adaptive river study retains one public river draw per turn update')


def root_snapshot(rows):
    """All board-compatible holdings and all played actions, never actual only."""
    indices = sorted(rows)
    actions = sorted({action for row in rows.values() for action in row})
    matrix = np.asarray([[rows[index].get(action, 0.) for action in actions]
                         for index in indices], dtype=np.float64)
    if (not indices or not actions or not np.isfinite(matrix).all()
            or (matrix < 0).any() or not np.allclose(matrix.sum(axis=1), 1., atol=1e-10, rtol=0)):
        raise ValueError('Invalid published all-hand root strategy')
    return tuple(indices), tuple(actions), matrix


def root_distance(previous, current):
    if previous[:2] != current[:2]:
        raise ValueError('Root strategy snapshots have different holding/action support')
    distances = .5 * np.abs(current[2] - previous[2]).sum(axis=1)
    return float(distances.max()), float(distances.mean())


class AdaptiveRiverSearchPolicy(ParallelSearchPolicy):
    def __init__(self, game, blueprint, config=None):
        self._checkpoints = defaultdict(dict)
        self._turn_progress = defaultdict(dict)
        self.last_solve_diagnostics = {}
        self._raw_certificate = None
        self._raw_certificate_iterations = -1
        self._published_certificate = None
        self._early_stop = False
        super().__init__(game, blueprint, config or AdaptiveRiverSearchConfig())

    def diagnostics(self):
        result = super().diagnostics()
        result['adaptive_checkpoints'] = deepcopy(dict(self._checkpoints))
        result['turn_progress'] = deepcopy(dict(self._turn_progress))
        return result

    @staticmethod
    def _add(target, key, values):
        row = target[str(key)]
        for name, value in values.items():
            row[name] = row.get(name, 0.) + value

    def _record_range_diagnostics(self, view, diagnostics):
        self.last_solve_diagnostics = deepcopy(diagnostics)

    def action_probabilities_from_view(self, view, *, decision_deadline=None):
        self._early_stop = False
        self.last_solve_diagnostics = {}
        before = self._stats[f'street_{view.street}_searched']
        result = super().action_probabilities_from_view(view, decision_deadline=decision_deadline)
        if self._early_stop:
            deployed = self._stats[f'street_{view.street}_searched'] > before
            self._stats['adaptive_early_stop_deployed' if deployed else 'adaptive_early_stop_fallback'] += 1
        return result

    def _late(self, view, public, reach, blueprint, deadline):
        self._raw_certificate = None
        self._raw_certificate_iterations = -1
        self._published_certificate = None
        try:
            return super()._late(view, public, reach, blueprint, deadline)
        finally:
            if self._published_certificate is not None:
                self._published_certificate.close()
                self._published_certificate = None

    def _river_admission_certificate(self, solver, deadline):
        # Reuse only an exact-iteration snapshot. Subsequent learning invalidates it.
        if self._raw_certificate is not None and self._raw_certificate_iterations == solver.iterations:
            self._stats['adaptive_admission_certificate_reused'] += 1
            return self._raw_certificate
        return super()._river_admission_certificate(solver, deadline)

    def _turn_advance(self, solver, view, blueprint, deadline):
        started = self._decision_started if self._decision_started is not None else time.monotonic()
        previous = None
        stats = None
        for probe in (*self.config.turn_probe_seconds, None):
            boundary = deadline if probe is None else min(deadline, started + probe)
            label = 'final' if probe is None else f'{probe:g}'
            if probe is not None and (boundary >= deadline or time.monotonic() >= boundary):
                self._add(self._turn_progress, label, {'skipped': 1})
                continue
            remaining = max(0, self.config.late_iterations - solver.iterations)
            stats = solver.advance(remaining, deadline=boundary)
            snapshot_started = time.monotonic()
            rows, _ = self._mixed_root_rows(solver, blueprint, stats['iterations'])
            current = root_snapshot(rows)
            values = dict(count=1, iterations_sum=stats['iterations'],
                          elapsed_seconds_sum=time.monotonic() - started,
                          distinct_boards_sum=stats.get('turn_distinct_boards', 0))
            if previous is not None:
                maximum, mean = root_distance(previous, current)
                values.update(comparisons=1, max_root_tv_sum=maximum, mean_root_tv_sum=mean)
            previous = current
            self._add(self._turn_progress, label, values)
            self._stats['adaptive_turn_snapshot_seconds'] += time.monotonic() - snapshot_started
            if (stats['stopped_reason'] not in ('deadline', 'iteration_budget')
                    or solver.iterations >= self.config.late_iterations):
                break
        return stats if stats is not None else solver.advance(0, deadline=deadline)

    def _checkpoint(self, solver, blueprint, deadline, previous):
        """Return immutable rows and gate status; learning is never modified here."""
        started = time.monotonic()
        label = str(solver.iterations)
        values = dict(checks=1, iterations_sum=solver.iterations)
        rows, _ = self._mixed_root_rows(solver, blueprint, solver.iterations)
        current = root_snapshot(rows)
        maximum = None
        if previous is not None:
            maximum, mean = root_distance(previous, current)
            values.update(comparisons=1, max_root_tv_sum=maximum, mean_root_tv_sum=mean)
        # A bounded check cannot consume all remaining learning or finalisation.
        check_deadline = min(deadline, time.monotonic() + min(CHECK_MAX_SECONDS,
                                        max(0., deadline - time.monotonic()) * .25))
        passed = False
        try:
            raw = solver.river_certificate(deadline=check_deadline)
            if raw is None:
                values['timeouts'] = 1
                return current, False
            self._raw_certificate, self._raw_certificate_iterations = raw, solver.iterations
            if self._published_certificate is None:
                from .adaptive_river_certificate import PublishedRiverCertificate
                # Bound both live solvers together, conservatively double-counting
                # any shared immutable data rather than hiding diagnostic memory.
                used = solver.diagnostics().get('peak_accounted_memory_bytes', 0)
                remaining_memory = self.config.max_memory_bytes - used
                if remaining_memory <= 0:
                    raise RangeSearchLimit('No remaining memory for deployed-root certificate')
                self._published_certificate = PublishedRiverCertificate(solver,
                    deadline=check_deadline, max_memory_bytes=remaining_memory)
            certificate = self._published_certificate.evaluate(solver, rows, deadline=check_deadline)
            if certificate is None:
                values['timeouts'] = 1
                return current, False
            residual = certificate['deployed_nash_conv_bb']
            values.update(certificates=1, deployed_nash_conv_bb_sum=residual,
                          raw_nash_conv_bb_sum=raw['search_nash_conv_bb'])
            self._stats['adaptive_deployed_certificate_count'] += 1
            self._stats['adaptive_deployed_nash_conv_bb_sum'] += residual
            raw_admitted = (raw['search_nash_conv_bb'] <= raw['blueprint_nash_conv_bb']
                            + self.config.river_certificate_tolerance_bb)
            passed = (math.isfinite(residual) and residual <= self.config.river_max_nash_conv_bb
                      and maximum is not None and maximum <= self.config.river_max_root_tv
                      and raw_admitted and solver.iterations >= self.config.late_min_iterations)
            values['gates_passed'] = int(passed)
            return current, passed
        except SearchBudgetExpired:
            values['timeouts'] = 1
            return current, False
        except RangeSearchLimit:
            values['resource_limits'] = 1
            return current, False
        finally:
            elapsed = time.monotonic() - started
            values['seconds'] = elapsed
            self._add(self._checkpoints, label, values)
            self._stats['adaptive_checkpoint_seconds'] += elapsed
            self._stats['adaptive_checkpoint_count'] += 1

    def _advance_range_search(self, solver, view, blueprint, deadline):
        if view.street == 2:
            return self._turn_advance(solver, view, blueprint, deadline)
        if not self.config.adaptive_enabled:
            return super()._advance_range_search(solver, view, blueprint, deadline)
        previous, streak = None, 0
        target = self.config.river_first_check
        while True:
            requested = min(target, self.config.late_iterations) - solver.iterations
            stats = solver.advance(max(0, requested), deadline=deadline)
            if (stats['stopped_reason'] != 'iteration_budget' or solver.iterations < target
                    or time.monotonic() >= deadline):
                return stats
            previous, passed = self._checkpoint(solver, blueprint, deadline, previous)
            streak = streak + 1 if passed else 0
            if streak >= self.config.river_stability_checks:
                solver.last_stop = 'adaptive_stable'
                self._early_stop = True
                self._stats['adaptive_early_stop_admitted'] += 1
                self._stats['adaptive_early_stop_iterations_sum'] += solver.iterations
                return solver.diagnostics()
            if solver.iterations >= self.config.late_iterations:
                return stats
            target *= self.config.river_check_growth
