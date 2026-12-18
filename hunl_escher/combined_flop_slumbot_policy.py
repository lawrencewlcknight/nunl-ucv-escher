"""Existing Slumbot deadline boundary around the combined balanced-flop agent.

The policy is exactly the candidate in the amended sweep-isolation experiment.
Continuation children are warmed by the owning search worker before live play.
"""
from __future__ import annotations

import time

from .advanced_slumbot import AdvancedSearchAgent, DecisionTimings
from .combined_flop_slumbot_config import (ACTION_SEED, DECISION_LIMIT_SECONDS,
    DECISION_SOFT_LIMIT_SECONDS, search_configuration, verify_tested_sources)
from .combined_balanced_flop_search import CombinedBalancedFlopConfig, CombinedBalancedFlopPolicy
from .game import load_hunl_game
from .play import Agent


class CombinedBalancedFlopSearchAgent(AdvancedSearchAgent):
    def __init__(self, kind="checkpoint", *, checkpoint=None, seed=ACTION_SEED,
                 deadline=None, search_seconds=DECISION_SOFT_LIMIT_SECONDS,
                 decision_limit_seconds=DECISION_LIMIT_SECONDS):
        if kind != "checkpoint":
            raise ValueError("Combined Slumbot requires the frozen P368 checkpoint")
        if (search_seconds != DECISION_SOFT_LIMIT_SECONDS
                or decision_limit_seconds != DECISION_LIMIT_SECONDS):
            raise ValueError("Reference combined Slumbot requires 60s search and 75s guard")
        verify_tested_sources()
        Agent.__init__(self, kind, checkpoint=checkpoint, seed=seed)
        self.policy = CombinedBalancedFlopPolicy(load_hunl_game(self.action_menu), self.policy,
            CombinedBalancedFlopConfig(**search_configuration()))
        self.search_seconds = search_seconds
        self.decision_limit_seconds = decision_limit_seconds
        self.deadline = deadline
        self.on_decision = None
        self._decision_timings = DecisionTimings(decision_limit_seconds)
        self._hand_timings = DecisionTimings(decision_limit_seconds)

    def choose(self, view):
        cpu_started, callback = time.process_time(), self.on_decision
        child_started = self.diagnostics().get('flop_rollout_worker_cpu_seconds', 0.)

        def measured(record):
            cpu = max(0., time.process_time() - cpu_started)
            child_cpu = max(0., self.diagnostics().get('flop_rollout_worker_cpu_seconds', 0.)
                            - child_started)
            elapsed = record["elapsed_seconds"]
            if callback is not None:
                callback(dict(record, cpu_seconds=cpu,
                    rollout_child_cpu_seconds=child_cpu,
                    total_cpu_seconds=cpu + child_cpu,
                    effective_cores=(cpu + child_cpu) / elapsed if elapsed > 0 else None,
                    branch_certificate=(self.policy.last_flop_certificate
                                        if view.street == 1 else None)))

        self.on_decision = measured
        try:
            return super().choose(view)
        finally:
            self.on_decision = callback

    def close(self):
        self.policy.close()
