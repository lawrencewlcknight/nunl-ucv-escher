"""Existing Slumbot deadline/commitment adapter around the card-parallel fixed-mixture agent."""
from __future__ import annotations

import time

from .advanced_slumbot import AdvancedSearchAgent, DecisionTimings
from .card_parallel_slumbot_config import (ACTION_SEED, DECISION_LIMIT_SECONDS,
    DECISION_SOFT_LIMIT_SECONDS, search_configuration, verify_tested_sources)
from .card_parallel_search import CardParallelSearchConfig, CardParallelSearchPolicy
from .game import load_hunl_game
from .play import Agent


class CardParallelSearchAgent(AdvancedSearchAgent):
    def __init__(self, kind="checkpoint", *, checkpoint=None, seed=ACTION_SEED,
                 deadline=None, search_seconds=DECISION_SOFT_LIMIT_SECONDS,
                 decision_limit_seconds=DECISION_LIMIT_SECONDS):
        if kind != "checkpoint":
            raise ValueError("Card-parallel Slumbot requires the frozen P368 checkpoint")
        if (search_seconds != DECISION_SOFT_LIMIT_SECONDS
                or decision_limit_seconds != DECISION_LIMIT_SECONDS):
            raise ValueError("Card-parallel Slumbot requires 60s search and 75s guard")
        verify_tested_sources()
        Agent.__init__(self, kind, checkpoint=checkpoint, seed=seed)
        self.policy = CardParallelSearchPolicy(load_hunl_game(self.action_menu), self.policy,
            CardParallelSearchConfig(**search_configuration()))
        self.search_seconds = search_seconds
        self.decision_limit_seconds = decision_limit_seconds
        self.deadline = deadline
        self.on_decision = None
        self._decision_timings = DecisionTimings(decision_limit_seconds)
        self._hand_timings = DecisionTimings(decision_limit_seconds)

    def choose(self, view):
        cpu_started, callback = time.process_time(), self.on_decision
        before = self.policy.diagnostics()

        def measured(record):
            cpu = max(0., time.process_time() - cpu_started)
            elapsed = record["elapsed_seconds"]
            if callback is not None:
                from .combined_search_evaluate import _process_peak_bytes
                diagnostic = self.policy.diagnostics()
                native = getattr(self.policy, 'last_solve_diagnostics', {})
                key = f'street_{view.street}_searched'
                applied = diagnostic.get(key, 0) > before.get(key, 0)
                mixture = ((self.policy.config.fixed_turn_mixture if view.street == 2
                            else self.policy.config.fixed_river_mixture)
                           if applied and view.street in (2, 3) else 0.)
                callback(dict(record, cpu_seconds=cpu,
                    effective_cores=cpu / elapsed if elapsed > 0 else None,
                    process_peak_rss_bytes=_process_peak_bytes(),
                    search_applied=applied, deployed_search_mixture=mixture,
                    completed_full_sweeps=native.get('completed_full_sweeps', 0) if view.street == 2 else 0,
                    complete_sweeps_per_decision_second=(native.get('completed_full_sweeps', 0) / elapsed
                        if view.street == 2 and elapsed > 0 else None),
                    native_resident_bytes=native.get('native_resident_bytes'),
                    peak_accounted_memory_bytes=native.get('peak_accounted_memory_bytes'),
                    native_peak_active_workers=native.get('native_peak_active_workers'),
                    native_card_workers=native.get('card_workers'),
                    native_parallel_card_capacity=native.get('native_parallel_card_capacity')))

        self.on_decision = measured
        try:
            return super().choose(view)
        finally:
            self.on_decision = callback

    def close(self):
        self.policy.close()
