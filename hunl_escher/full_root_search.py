"""Full legal P368 root actions with the existing Combined policy boundary."""
from __future__ import annotations

from dataclasses import dataclass

from .combined_search import CombinedSearchConfig, CombinedSearchPolicy
from .range_search import RangeSearchLimit


FULL_ROOT_SEARCH_REVISION = 1


@dataclass(frozen=True)
class FullRootSearchConfig(CombinedSearchConfig):
    seed: int = 20261231
    solver_threads: int = 12


class FullRootSearchPolicy(CombinedSearchPolicy):
    """Accept search only after complete all-hand/action root learning.

    All original admission rules, N/(N+64) weighting, deadline finalization and
    immutable actually-played likelihood commitments remain in the parent.
    A rejected root returns the entire blueprint, including its omitted bets.
    """

    def __init__(self, game, blueprint, config=None):
        super().__init__(game, blueprint, config or FullRootSearchConfig())

    def _make_range_search(self, street, *args, **kwargs):
        from .full_root_range_search import FullRootRangeSearch
        kwargs['batch_size'] = 48 if street == 2 else 1
        return FullRootRangeSearch(*args, **kwargs)

    def _mixed_root_rows(self, solver, blueprint, iterations):
        try:
            solver.validate_root_learning(blueprint, iterations)
        except RangeSearchLimit:
            self._stats['full_root_rejected_coverage'] += 1
            raise
        self._stats['full_root_coverage_certificates'] += 1
        self._stats['full_root_certified_holding_rows'] += len(blueprint)
        self._stats['full_root_certified_action_cells'] += len(blueprint) * len(solver.actions)
        return super()._mixed_root_rows(solver, blueprint, iterations)
