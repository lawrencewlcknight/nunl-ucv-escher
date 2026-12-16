"""Resident native search, retaining the existing parallel agent's playing rules.

Only the range-solving backend changes. P368, observations, committed beliefs,
restricted betting tree, acceptance tests and deadline finalisation are shared
with the parallel control. The common experiment raises both iteration ceilings.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

from .advanced_search import finalization_reserve
from .modicum import normalise
from .parallel_search import ParallelSearchConfig, ParallelSearchPolicy
from .range_search import RangeSearchLimit
from .slumbot_search_policy import SlumbotSearchPolicy


THROUGHPUT_SEARCH_REVISION = 1
COMMON_ITERATION_CEILING = 1048576


@dataclass(frozen=True)
class ThroughputSearchConfig(ParallelSearchConfig):
    seed: int = 20261217
    late_iterations: int = COMMON_ITERATION_CEILING

    def __post_init__(self):
        super().__post_init__()
        if self.batch_size != 1:
            raise ValueError('Throughput search preserves one public card per update')
        if self.solver_threads > 16:
            raise ValueError('Throughput search supports at most 16 native threads')


class ThroughputSearchPolicy(ParallelSearchPolicy):
    """Identical search acceptance and commitment around a new native backend."""
    def __init__(self, game, blueprint, config=None):
        super().__init__(game, blueprint, config or ThroughputSearchConfig())

    def action_probabilities_from_view(self, view, *, decision_deadline=None):
        self._decision_started, self._late_finished = time.monotonic(), None
        try:
            return SlumbotSearchPolicy.action_probabilities_from_view(
                self, view, decision_deadline=decision_deadline)
        finally:
            if self._late_finished is not None:
                self._stats['throughput_finalization_seconds'] += time.monotonic() - self._late_finished
            else:
                self._stats['throughput_preprocessing_seconds'] += time.monotonic() - self._decision_started

    def _late(self, view, public, reach, blueprint, deadline):
        from .throughput_range_search import ThroughputRangeSearch
        config = self.config
        if self._decision_started is not None:
            self._stats['throughput_preprocessing_seconds'] += time.monotonic() - self._decision_started
        solver, prepared = None, time.monotonic()
        try:
            # Reserve finalisation before construction too. Expensive setup is
            # part of the same allowance, not a fresh solver-only clock.
            finish_reserve = finalization_reserve(max(0., deadline - prepared))
            solver = ThroughputRangeSearch(
                self.game, public, reach, self.oracle,
                seed=self.rng.getrandbits(64), max_raises=config.late_max_raises,
                max_nodes=config.late_max_nodes, average_delay=config.late_average_delay,
                deadline=deadline - finish_reserve, future_initialization='uniform',
                threads=config.solver_threads, batch_size=config.batch_size,
                max_memory_bytes=config.max_memory_bytes, shared_cache=self.shared_cache)
            self._stats['throughput_construction_seconds'] += time.monotonic() - prepared
            remaining = max(0., deadline - time.monotonic())
            certificate_reserve = min(1., remaining * .1) if view.street == 3 else 0.
            solve_started = time.monotonic()
            stats = solver.advance(config.late_iterations,
                deadline=deadline - certificate_reserve - finish_reserve)
            self._stats['throughput_solve_seconds'] += time.monotonic() - solve_started
            self._stats['late_completed_iterations'] += stats['iterations']
            self._stats['late_stop_' + stats['stopped_reason']] += 1
            for key in ('public_samples', 'public_card_evaluations', 'aborted_batches'):
                self._stats['throughput_' + key] += stats.get(key, 0)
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
                certificate = solver.river_certificate(deadline=deadline - finish_reserve)
                self._stats['throughput_certificate_seconds'] += time.monotonic() - certificate_started
                if certificate is None:
                    self._stats['river_rejected_certificate_timeout'] += 1
                    return blueprint, False
                self._stats['river_certificate_count'] += 1
                self._stats['river_search_nash_conv_bb_sum'] += certificate['search_nash_conv_bb']
                self._stats['river_blueprint_nash_conv_bb_sum'] += certificate['blueprint_nash_conv_bb']
                if certificate['search_nash_conv_bb'] > certificate['blueprint_nash_conv_bb'] + config.river_certificate_tolerance_bb:
                    self._stats['river_rejected_nash_conv'] += 1
                    return blueprint, False
            learned, actions = solver.root_policy(), solver.actions
            # A frozen-profile batch is ONE update, regardless of its number
            # of public cards. It must not artificially weaken the prior.
            weight = config.late_max_mixture * stats['iterations'] / (stats['iterations'] + config.late_prior_iterations)
            rows = {index: normalise({a: (1 - weight) * p + weight *
                         (float(learned[index, actions.index(a)]) if a in actions else 0.)
                         for a, p in prior.items()}) for index, prior in blueprint.items()}
            self._stats['late_mixture_sum'] += weight
            self._stats['late_board_samples'] += stats.get('turn_distinct_boards', 0)
            self._stats['late_all_hand_root_updates'] += stats['iterations'] * len(blueprint)
            return rows, True
        except RangeSearchLimit as exc:
            self._stats['late_stop_structural_limit'] += 1
            if 'max_memory_bytes' in str(exc):
                self._stats['throughput_memory_limit_fallbacks'] += 1
            return blueprint, False
        finally:
            if solver is not None:
                try:
                    diagnostics = solver.diagnostics() if hasattr(solver, 'diagnostics') else {}
                    for key, value in diagnostics.items():
                        # Configuration is already recorded verbatim. Adding
                        # per-solve means/minima or configured thread counts
                        # across hands would manufacture misleading metrics.
                        if key in ('threads_per_decision', 'batch_size', 'average_delay',
                                   'chance_importance', 'root_private_hands',
                                   'turn_board_min_sweeps', 'turn_board_mean_sweeps',
                                   'turn_board_median_sweeps'):
                            continue
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            name = 'throughput_backend_' + key
                            if 'peak' in key or 'bytes' in key:
                                self._stats[name] = max(self._stats[name], value)
                            else:
                                self._stats[name] += value
                finally:
                    solver.close()
            self._late_finished = time.monotonic()
