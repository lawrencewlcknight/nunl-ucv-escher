"""Add the tested balanced flop search to the unchanged combined late solver.

The candidate and CombinedSearchPolicy share the same turn/river engine,
admission, finalisation and immutable action-likelihood boundary. Only flop
search is added. Its continuation values still use the bilateral P368 policy
portfolio: they are not nested evaluations of future combined re-solving.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import random

from .balanced_flop_search import BalancedFlopSearchConfig, BalancedFlopSearchPolicy
from .combined_search import COMMON_ITERATION_CEILING, CombinedSearchConfig, CombinedSearchPolicy


COMBINED_BALANCED_FLOP_REVISION = 1


@dataclass(frozen=True)
class CombinedBalancedFlopConfig(BalancedFlopSearchConfig):
    seed: int = 20261223
    solver_threads: int = 12
    parallel_rollout_workers: int = 10
    late_iterations: int = COMMON_ITERATION_CEILING
    batch_size: int = 48
    turn_min_iterations: int = 64
    max_decision_seconds: float = 60.

    def __post_init__(self):
        super().__post_init__()
        # Validate the shared configuration using the control's own contract.
        # Single inheritance avoids two competing policy/configuration MROs.
        CombinedSearchConfig(**{field.name: getattr(self, field.name)
                                for field in fields(CombinedSearchConfig)})


class CombinedBalancedFlopPolicy(CombinedSearchPolicy):
    """One policy/commit boundary, plus the established balanced flop method."""

    def __init__(self, game, blueprint, config=None):
        config = config or CombinedBalancedFlopConfig()
        # Use the tested flop stream without consuming late-search randomness.
        self.flop_rng = random.Random(config.seed ^ 0xF10F128)
        super().__init__(game, blueprint, config)

    def reset_hand(self):
        super().reset_hand()
        self.last_flop_certificate = None

    def _search_enabled_for_street(self, street):
        return street >= 1

    # This method has no super() dependency. Reuse it directly, rather than
    # maintaining a second copy of the sampling/support/stability algorithm.
    _early = BalancedFlopSearchPolicy._early

    def action_probabilities_from_view(self, view, *, decision_deadline=None):
        self.last_flop_certificate = None
        before = self._stats.get('street_1_searched', 0)
        result = super().action_probabilities_from_view(view, decision_deadline=decision_deadline)
        if view.street == 1:
            accepted = self._stats.get('street_1_searched', 0) > before
            self._stats['flop_searched_decisions' if accepted else 'flop_fallback_decisions'] += 1
        return result
