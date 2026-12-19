"""Isolate deployment weight while sharing the complete card-parallel solver.

Both arms inherit the same admission, deadline and immutable commitment boundary.
The candidate restores N/(N+64) on the turn; accepted river search remains 100%.
"""
from __future__ import annotations

from dataclasses import dataclass

from .card_parallel_search import CardParallelSearchConfig, CardParallelSearchPolicy
from .combined_search import CombinedSearchPolicy
from .parallel_search import ParallelSearchPolicy


ARMS = ('sweep_dependent', 'fixed')
CARD_PARALLEL_WEIGHT_REVISION = 1


@dataclass(frozen=True)
class CardParallelWeightConfig(CardParallelSearchConfig):
    seed: int = 20261230
    turn_weighting: str = 'fixed'

    def __post_init__(self):
        super().__post_init__()
        if self.turn_weighting not in ARMS:
            raise ValueError('turn_weighting must be sweep_dependent or fixed')
        if self.fixed_turn_mixture != .875 or self.fixed_river_mixture != 1.:
            raise ValueError('The weight diagnostic fixes turn mixture .875 and river mixture 1')
        if self.late_prior_iterations != 64:
            raise ValueError('The sweep-dependent diagnostic requires a 64-sweep prior')


class CardParallelWeightPolicy(CardParallelSearchPolicy):
    def __init__(self, game, blueprint, config=None):
        super().__init__(game, blueprint, config or CardParallelWeightConfig())

    def reset_hand(self):
        super().reset_hand()
        self.last_deployed_search_mixture = 0.

    def _mixed_root_rows(self, solver, blueprint, iterations):
        if solver.street == 2 and self.config.turn_weighting == 'sweep_dependent':
            return ParallelSearchPolicy._mixed_root_rows(self, solver, blueprint, iterations)
        return super()._mixed_root_rows(solver, blueprint, iterations)

    def action_probabilities_from_view(self, view, *, decision_deadline=None):
        key = f'street_{view.street}_searched'
        before = self._stats[key]
        # The fixed-mixture parent's wrapper assumes .875 in its counters.
        # Enter its immediate base to retain every search/commitment operation,
        # then report only the mixture of the strategy actually returned.
        self.last_deployed_search_mixture = 0.
        result = CombinedSearchPolicy.action_probabilities_from_view(
            self, view, decision_deadline=decision_deadline)
        if view.street in (2, 3):
            deployed = self._stats[key] > before
            street = 'turn' if view.street == 2 else 'river'
            self.last_deployed_search_mixture = (
                self.last_turn_deployed_mixture if view.street == 2 else 1.) if deployed else 0.
            self._stats[f'card_parallel_{street}_deployed_mixture_sum'] += self.last_deployed_search_mixture
            suffix = 'searched_decisions' if deployed else 'fallback_decisions'
            self._stats[f'card_parallel_{street}_{suffix}'] += 1
        return result
