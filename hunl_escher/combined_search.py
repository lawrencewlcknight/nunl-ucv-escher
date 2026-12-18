"""Combined throughput and full-river enumeration candidate.

The established policy boundary owns observation, immutable action likelihoods,
60-second inclusive decision deadlines, admission and conservative P368 fallback.
Only the late-street numerical engine differs from the compiled parallel control.
"""
from __future__ import annotations

from dataclasses import dataclass

from .river_sweep_search import RiverSweepSearchConfig, RiverSweepSearchPolicy

COMBINED_SEARCH_REVISION = 1
COMMON_ITERATION_CEILING = 1048576


@dataclass(frozen=True)
class CombinedSearchConfig(RiverSweepSearchConfig):
    seed: int = 20261222
    solver_threads: int = 8
    late_iterations: int = COMMON_ITERATION_CEILING
    batch_size: int = 48
    turn_min_iterations: int = 64
    max_decision_seconds: float = 60.

    def __post_init__(self):
        super().__post_init__()
        if self.solver_threads > 16:
            raise ValueError('Combined search supports at most 16 native threads')


class CombinedSearchPolicy(RiverSweepSearchPolicy):
    """Use resident bank-switching kernels on both turn and river."""

    def __init__(self, game, blueprint, config=None):
        super().__init__(game, blueprint, config or CombinedSearchConfig())

    def _make_range_search(self, street, *args, **kwargs):
        from .combined_range_search import CombinedRangeSearch
        kwargs['batch_size'] = 48 if street == 2 else 1
        return CombinedRangeSearch(*args, **kwargs)
