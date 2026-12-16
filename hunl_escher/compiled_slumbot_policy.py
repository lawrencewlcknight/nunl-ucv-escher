"""Slumbot action adapter around the unchanged, tested ParallelSearchPolicy."""
from __future__ import annotations

import time

from .advanced_slumbot import AdvancedSearchAgent, DecisionTimings
from .compiled_slumbot_config import (ACTION_SEED, DECISION_LIMIT_SECONDS,
    DECISION_SOFT_LIMIT_SECONDS, search_configuration, verify_tested_sources)
from .game import load_hunl_game
from .parallel_search import ParallelSearchConfig, ParallelSearchPolicy
from .play import Agent


class CompiledSearchAgent(AdvancedSearchAgent):
    """Reuse tested deadlines/sampling/commitment; only select the compiled policy."""
    def __init__(self, kind='checkpoint', *, checkpoint=None, seed=ACTION_SEED, deadline=None,
                 search_seconds=DECISION_SOFT_LIMIT_SECONDS,
                 decision_limit_seconds=DECISION_LIMIT_SECONDS):
        if kind != 'checkpoint':
            raise ValueError('Compiled Slumbot requires the frozen P368 checkpoint')
        if search_seconds != DECISION_SOFT_LIMIT_SECONDS or decision_limit_seconds != DECISION_LIMIT_SECONDS:
            raise ValueError('Tested compiled Slumbot requires 60-second search and 75-second guard')
        verify_tested_sources()
        Agent.__init__(self, kind, checkpoint=checkpoint, seed=seed)
        self.policy = ParallelSearchPolicy(load_hunl_game(self.action_menu), self.policy,
                                           ParallelSearchConfig(**search_configuration()))
        self.search_seconds = search_seconds
        self.decision_limit_seconds = decision_limit_seconds
        self.deadline = deadline
        self.on_decision = None
        self._decision_timings = DecisionTimings(decision_limit_seconds)
        self._hand_timings = DecisionTimings(decision_limit_seconds)

    def choose(self, view):
        cpu_started, callback = time.process_time(), self.on_decision

        def measured(record):
            cpu = max(0., time.process_time() - cpu_started)
            elapsed = record['elapsed_seconds']
            if callback is not None:
                callback(dict(record, cpu_seconds=cpu,
                    effective_cores=cpu / elapsed if elapsed > 0 else None))

        self.on_decision = measured
        try:
            return super().choose(view)
        finally:
            self.on_decision = callback

    def close(self):
        self.policy.close()
