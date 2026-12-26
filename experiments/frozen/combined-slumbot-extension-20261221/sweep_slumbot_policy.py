"""Variant-explicit adapter around unchanged historical P368 search policies."""
from __future__ import annotations

import time

from .advanced_slumbot import AdvancedSearchAgent, DecisionTimings
from .sweep_slumbot_config import (DECISION_LIMIT_SECONDS, DECISION_SOFT_LIMIT_SECONDS,
    action_seed, search_configuration, validate_variant, verify_tested_sources)
from .game import load_hunl_game
from .play import Agent


def backend_module(variant):
    validate_variant(variant)
    if variant == 'combined':
        from . import combined_range_search
        return combined_range_search
    from . import river_sweep_range_search
    return river_sweep_range_search


def make_search_policy(variant, game, blueprint, configuration=None):
    """Only policy/backend class differs; the original settings stay identical."""
    validate_variant(variant)
    config = search_configuration(variant) if configuration is None else dict(configuration)
    if variant == 'combined':
        from .combined_search import CombinedSearchConfig, CombinedSearchPolicy
        return CombinedSearchPolicy(game, blueprint, CombinedSearchConfig(**config))
    from .river_sweep_search import RiverSweepSearchConfig, RiverSweepSearchPolicy
    return RiverSweepSearchPolicy(game, blueprint, RiverSweepSearchConfig(**config))


class SweepSearchAgent(AdvancedSearchAgent):
    def __init__(self, kind='checkpoint', *, variant, checkpoint=None, seed=None,
                 deadline=None, search_seconds=DECISION_SOFT_LIMIT_SECONDS,
                 decision_limit_seconds=DECISION_LIMIT_SECONDS):
        validate_variant(variant)
        if kind != 'checkpoint':
            raise ValueError('Sweep Slumbot requires the frozen P368 checkpoint')
        if search_seconds != DECISION_SOFT_LIMIT_SECONDS or decision_limit_seconds != DECISION_LIMIT_SECONDS:
            raise ValueError('Sweep Slumbot requires 60s search and 75s guard')
        verify_tested_sources()
        Agent.__init__(self, kind, checkpoint=checkpoint,
                       seed=action_seed(variant) if seed is None else seed)
        self.policy = make_search_policy(variant, load_hunl_game(self.action_menu), self.policy)
        self.variant = variant
        self.search_seconds, self.decision_limit_seconds = search_seconds, decision_limit_seconds
        self.deadline, self.on_decision = deadline, None
        self._decision_timings = DecisionTimings(decision_limit_seconds)
        self._hand_timings = DecisionTimings(decision_limit_seconds)

    def choose(self, view):
        cpu_started, callback = time.process_time(), self.on_decision
        before = self.policy.diagnostics()
        def measured(record):
            cpu, elapsed = max(0., time.process_time() - cpu_started), record['elapsed_seconds']
            if callback is not None:
                from .combined_search_evaluate import _process_peak_bytes
                after = self.policy.diagnostics()
                native = getattr(self.policy, 'last_solve_diagnostics', {})
                applied = after.get(f'street_{view.street}_searched', 0) > before.get(f'street_{view.street}_searched', 0)
                mixture = (after.get('late_mixture_sum', 0.) - before.get('late_mixture_sum', 0.)) if applied else 0.
                callback(dict(record, variant=self.variant, cpu_seconds=cpu,
                    effective_cores=cpu/elapsed if elapsed > 0 else None,
                    process_peak_rss_bytes=_process_peak_bytes(), search_applied=applied,
                    deployed_search_mixture=mixture,
                    completed_full_sweeps=native.get('completed_full_sweeps', 0) if view.street == 2 else 0,
                    peak_accounted_memory_bytes=native.get('peak_accounted_memory_bytes'),
                    native_peak_active_workers=native.get('native_peak_active_workers')))
        self.on_decision = measured
        try:
            return super().choose(view)
        finally:
            self.on_decision = callback

    def close(self):
        self.policy.close()
