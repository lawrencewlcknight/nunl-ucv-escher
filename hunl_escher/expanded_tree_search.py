"""Expanded P368 turn/river menus with a longer, explicitly inclusive budget."""
from __future__ import annotations

from dataclasses import dataclass
import time

from .combined_search import CombinedSearchConfig, CombinedSearchPolicy
from .range_search import RangeSearchLimit


EXPANDED_TREE_SEARCH_REVISION = 1
TREE_FINALIZATION_RESERVE_SECONDS = 15.


@dataclass(frozen=True)
class ExpandedTreeSearchConfig(CombinedSearchConfig):
    seed: int = 20270101
    solver_threads: int = 12
    max_decision_seconds: float = 300.
    max_memory_bytes: int = 32 * 1024**3


class ExpandedTreeSearchPolicy(CombinedSearchPolicy):
    """Deploy only fully constructed and atomically learned intended trees."""

    def __init__(self, game, blueprint, config=None):
        super().__init__(game, blueprint, config or ExpandedTreeSearchConfig())

    def _make_range_search(self, street, *args, **kwargs):
        from .expanded_tree_range_search import ExpandedTreeRangeSearch
        kwargs['batch_size'] = 48 if street == 2 else 1
        return ExpandedTreeRangeSearch(*args, **kwargs)

    def _late(self, view, public, reach, blueprint, deadline):
        # Withhold the full allowance before construction, so slow preparation
        # cannot consume the time needed to certify/close the much larger tree.
        # The unchanged outer boundary still enforces the actual 300-second
        # deadline after all rows and immutable commitments are finalized.
        reserve = TREE_FINALIZATION_RESERVE_SECONDS
        if deadline-time.monotonic() <= reserve:
            self._stats['expanded_tree_rejected_finalization_reserve'] += 1
            self._late_finished = time.monotonic()
            return blueprint, False
        self._stats['expanded_tree_finalization_reserve_seconds'] += reserve
        return super()._late(view, public, reach, blueprint, deadline-reserve)

    def _mixed_root_rows(self, solver, blueprint, iterations):
        try:
            solver.validate_tree_learning(blueprint, iterations)
        except RangeSearchLimit:
            self._stats['expanded_tree_rejected_coverage'] += 1
            raise
        self._stats['expanded_tree_coverage_certificates'] += 1
        self._stats['expanded_tree_certified_root_holding_rows'] += len(blueprint)
        return super()._mixed_root_rows(solver, blueprint, iterations)
