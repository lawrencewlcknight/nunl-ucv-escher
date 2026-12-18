"""Matched throughput agents differing only in turn chance integration.

Both use the resident compiled engine, the corrected inclusive decision
deadline, immutable played-policy commitments and P368 on preflop/flop.
One sampled public river or all 48 public rivers form ONE complete CFR round.
The common 64-round admission replaces the historical sampled arm's 512-round
minimum for this fresh comparison; the separate board-coverage guard remains.
"""
from __future__ import annotations

from dataclasses import dataclass

from .parallel_search import ParallelSearchConfig
from .river_sweep_search import RiverSweepSearchPolicy

SWEEP_ISOLATION_REVISION = 1
COMMON_ITERATION_CEILING = 1048576


@dataclass(frozen=True)
class SweepIsolationConfig(ParallelSearchConfig):
    seed: int = 20261223
    solver_threads: int = 8
    late_iterations: int = COMMON_ITERATION_CEILING
    batch_size: int = 48
    turn_min_iterations: int = 64
    max_decision_seconds: float = 60.

    def __post_init__(self):
        super().__post_init__()
        if self.batch_size not in (1, 48):
            raise ValueError('Choose one sampled river or a complete 48-card sweep')
        if self.solver_threads > 16:
            raise ValueError('Resident search supports at most 16 native threads')
        if self.turn_min_iterations < 64:
            raise ValueError('Both agents require at least 64 completed turn rounds')


class SweepIsolationPolicy(RiverSweepSearchPolicy):
    """Share all policy handling and numerical code between the two agents.

The inherited ``river_sweep_*`` diagnostic names record turn deployment for
both modes for backwards compatibility; ``batch_size`` identifies whether
those rounds sampled one card or enumerated every public river.
"""

    def __init__(self, game, blueprint, config=None):
        super().__init__(game, blueprint, config or SweepIsolationConfig())

    def _make_range_search(self, street, *args, **kwargs):
        from .combined_range_search import CombinedRangeSearch
        kwargs['batch_size'] = self.config.batch_size if street == 2 else 1
        return CombinedRangeSearch(*args, **kwargs)
