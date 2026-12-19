"""Card-parallel full river sweeps with a fixed deployment mixture.

The existing admission, finalization and immutable action-commitment boundary
remains authoritative. More completed sweeps never increase the configured
search weight. Unsupported or late candidates still fall back entirely to P368.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from .combined_search import CombinedSearchConfig, CombinedSearchPolicy
from .modicum import normalise


CARD_PARALLEL_SEARCH_REVISION = 1


@dataclass(frozen=True)
class CardParallelSearchConfig(CombinedSearchConfig):
    solver_threads: int = 16
    card_workers: int = 4
    fixed_turn_mixture: float = .875
    fixed_river_mixture: float = 1.

    def __post_init__(self):
        super().__post_init__()
        if type(self.card_workers) is not int or not 1 <= self.card_workers <= min(4, self.solver_threads):
            raise ValueError('card_workers must be between one and min(4, total native threads)')
        for name in ('fixed_turn_mixture', 'fixed_river_mixture'):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f'{name} must be finite and in (0,1]')
        if self.late_max_mixture != 1.:
            raise ValueError('Use fixed_turn_mixture/fixed_river_mixture for deployment weights')


class CardParallelSearchPolicy(CombinedSearchPolicy):
    def __init__(self, game, blueprint, config=None):
        super().__init__(game, blueprint, config or CardParallelSearchConfig())

    def _make_range_search(self, street, *args, **kwargs):
        from .card_parallel_range_search import CardParallelRangeSearch
        kwargs['batch_size'] = 48 if street == 2 else 1
        kwargs['card_workers'] = self.config.card_workers
        return CardParallelRangeSearch(*args, **kwargs)

    def _record_range_diagnostics(self, view, diagnostics):
        # Preserve per-decision configuration in the detailed snapshot, but do
        # not add configured capacities once per hand to cumulative counters.
        super()._record_range_diagnostics(view, diagnostics)
        for name in ('card_workers', 'native_parallel_card_capacity',
                     'native_total_worker_limit', 'native_card_contexts'):
            diagnostics.pop(name, None)

    def _mixed_root_rows(self, solver, blueprint, iterations):
        # Admission is checked by the inherited _late method before this call.
        # Mix over the full blueprint action menu, including omitted search bets.
        if solver.street not in (2, 3):
            raise ValueError('Card-parallel deployment is restricted to turn and river')
        weight = (self.config.fixed_turn_mixture if solver.street == 2
                  else self.config.fixed_river_mixture)
        learned, actions = solver.root_policy(), solver.actions
        columns = {action: column for column, action in enumerate(actions)}
        rows = {index: normalise({action: (1 - weight) * probability + weight *
            (float(learned[index, columns[action]]) if action in columns else 0.)
            for action, probability in prior.items()}) for index, prior in blueprint.items()}
        return rows, weight

    def action_probabilities_from_view(self, view, *, decision_deadline=None):
        key = f'street_{view.street}_searched'
        before = self._stats[key]
        result = super().action_probabilities_from_view(view, decision_deadline=decision_deadline)
        if view.street in (2, 3):
            street = 'turn' if view.street == 2 else 'river'
            deployed = self._stats[key] > before
            weight = (self.config.fixed_turn_mixture if view.street == 2
                      else self.config.fixed_river_mixture)
            self._stats[f'card_parallel_{street}_deployed_mixture_sum'] += weight if deployed else 0.
            self._stats[f'card_parallel_{street}_' + ('searched_decisions' if deployed else 'fallback_decisions')] += 1
        return result
