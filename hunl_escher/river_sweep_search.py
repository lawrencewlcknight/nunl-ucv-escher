"""Full public-river enumeration with the existing advanced policy boundary.

A full turn sweep is one frozen-profile update, never 48 learning rounds.
The 64-sweep admission is an explicit experimental choice, not an equivalence
to the control's 512 sampled rounds. Real-checkpoint qualification precedes play.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

from .parallel_search import ParallelSearchConfig, ParallelSearchPolicy


RIVER_SWEEP_SEARCH_REVISION = 1


@dataclass(frozen=True)
class RiverSweepSearchConfig(ParallelSearchConfig):
    seed: int = 20261219
    solver_threads: int = 12
    batch_size: int = 48
    late_iterations: int = 1048576
    turn_min_iterations: int = 64

    def __post_init__(self):
        super().__post_init__()
        if self.batch_size != 48:
            raise ValueError('River sweeps require all 48 public cards')
        if self.turn_min_iterations < 64:
            raise ValueError('The experiment requires at least 64 complete turn sweeps')


class RiverSweepSearchPolicy(ParallelSearchPolicy):
    """Change turn chance integration only; river uses the original backend."""

    def __init__(self, game, blueprint, config=None):
        super().__init__(game, blueprint, config or RiverSweepSearchConfig())

    def reset_hand(self):
        super().reset_hand()
        self.last_solve_diagnostics = {}
        self.last_turn_mixture = 0.
        self.last_turn_deployed_mixture = 0.

    def _make_range_search(self, street, *args, **kwargs):
        if street == 2:
            from .river_sweep_range_search import RiverSweepRangeSearch
            return RiverSweepRangeSearch(*args, **kwargs)
        # The experiment's 48-card batch setting must not affect river search,
        # including its workspace allocation and its alternating CFR+ updates.
        kwargs['batch_size'] = 1
        return super()._make_range_search(street, *args, **kwargs)

    def _record_range_diagnostics(self, view, diagnostics):
        self.last_solve_diagnostics = deepcopy(diagnostics)

    def _late(self, view, public, reach, blueprint, deadline):
        before_rounds = self._stats['late_completed_iterations']
        before_mixture = self._stats['late_mixture_sum']
        try:
            return super()._late(view, public, reach, blueprint, deadline)
        finally:
            if view.street == 2:
                rounds = self._stats['late_completed_iterations'] - before_rounds
                self.last_turn_mixture = self._stats['late_mixture_sum'] - before_mixture
                self._stats['river_sweep_turn_update_rounds'] += rounds
                self._stats['river_sweep_turn_mixture_sum'] += self.last_turn_mixture

    def action_probabilities_from_view(self, view, *, decision_deadline=None):
        self.last_solve_diagnostics = {}
        self.last_turn_mixture = self.last_turn_deployed_mixture = 0.
        before = self._stats['street_2_searched']
        result = super().action_probabilities_from_view(view, decision_deadline=decision_deadline)
        if view.street == 2:
            applied = self._stats['street_2_searched'] > before
            self.last_turn_deployed_mixture = self.last_turn_mixture if applied else 0.
            self._stats['river_sweep_turn_deployed_mixture_sum'] += self.last_turn_deployed_mixture
            key = 'river_sweep_turn_searched_decisions' if applied else 'river_sweep_turn_fallback_decisions'
            self._stats[key] += 1
        return result
