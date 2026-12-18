"""Flop-only bilateral sampled search, with the tested compiled late solver.

The blueprint and all late-street algorithm settings remain frozen. Flop uses
128 fixed private-hand buckets and four hidden continuation choices per seat.
Fresh direct rollouts avoid a learned payoff model; they still have sampling
error and do not model future re-solving exactly. This is an experimental
abstraction, not a reproduction or a full-game safety guarantee for Modicum.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time
from typing import ClassVar

import numpy as np

from .advanced_search import balanced_sampler, finalization_reserve, hand_buckets
from .flop_rollouts import BatchedContinuations, build_tree, check
from .modicum import HANDS, HAND_INDEX, normalise
from .parallel_search import ParallelSearchConfig, ParallelSearchPolicy
from .search_cfr import SearchBudgetExpired

FLOP_SEARCH_REVISION = 1


@dataclass(frozen=True)
class FlopSearchConfig(ParallelSearchConfig):
    FLOP_BUCKETS: ClassVar[int] = 128
    solver_threads: int = 12
    late_iterations: int = 1048576
    flop_samples_per_batch: int = 24
    flop_rollouts: int = 1
    flop_uncertainty_stride: int = 16
    flop_max_batches: int = 1048576
    flop_max_nodes: int = 1024
    flop_max_raises: int = 2
    flop_action_exploration: float = .5
    flop_checkcall_proposal_mass: float = .8

    def __post_init__(self):
        super().__post_init__()
        for name in ('flop_samples_per_batch', 'flop_rollouts', 'flop_uncertainty_stride', 'flop_max_batches',
                     'flop_max_nodes', 'flop_max_raises'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.flop_samples_per_batch > 1024 or self.flop_max_nodes > 100000:
            raise ValueError('Flop allocation exceeds its bounded experiment limits')
        if self.early_buckets != self.FLOP_BUCKETS:
            raise ValueError(f'This experiment fixes the flop abstraction at {self.FLOP_BUCKETS} buckets')
        for name in ('flop_action_exploration', 'flop_checkcall_proposal_mass'):
            if not math.isfinite(getattr(self, name)) or not 0 <= getattr(self, name) <= 1:
                raise ValueError(f'{name} must lie in [0,1]')
        if self.flop_checkcall_proposal_mass == 1:
            raise ValueError('Check/call proposal must retain full action support')


def coverage(solver, tree, minimum):
    """Reach mass with measured support, never a convergence certificate.

    Response/continuation support uses the strongest supported information set
    for each own-hand bucket. It does not assert that every public branch has
    converged. Unvisited strategies retain their blueprint/continuation priors.
    Full per-node counts remain available from the native solver for audits.
    """
    def mature(counts):
        return np.minimum(counts['regret_updates'], counts['average_updates'])
    root_updates = mature(solver.counts(0))
    response = np.zeros(len(root_updates))
    for node in tree.response_nodes:
        response = np.maximum(response, mature(solver.counts(node)))
    continuation = [np.zeros(len(root_updates)), np.zeros(len(root_updates))]
    for node in tree.nodes:
        if node['kind'] == 'boundary':
            for player in (0, 1):
                continuation[player] = np.maximum(continuation[player],
                    mature(solver.continuation_counts(node['boundary'], player)))
    actor = tree.nodes[0]['player']
    def mass(counts, player):
        valid = tree.labels >= 0
        return float(tree.marginals[player][valid] @ (counts[tree.labels[valid]] >= minimum))
    has_boundary = any(node['kind'] == 'boundary' for node in tree.nodes)
    # A call/fold decision facing an all-in has no opponent response or hidden
    # continuation choice. Missing decision classes are not missing evidence.
    values = dict(root=mass(root_updates, actor),
                  opponent_response=mass(response, 1-actor) if tree.response_nodes else 1.,
                  continuation_0=mass(continuation[0], 0) if has_boundary else 1.,
                  continuation_1=mass(continuation[1], 1) if has_boundary else 1.)
    return values, root_updates


class FlopSearchPolicy(ParallelSearchPolicy):
    """One observation/commit boundary and one belief history across all streets."""
    def __init__(self, game, blueprint, config=None):
        config = config or FlopSearchConfig()
        # Early decisions must not consume the late solver's random stream.
        self.flop_rng = random.Random(config.seed ^ 0xF10F128)
        super().__init__(game, blueprint, config)

    def _search_enabled_for_street(self, street):
        return street >= 1

    def action_probabilities_from_view(self, view, *, decision_deadline=None):
        before = self._stats.get('street_1_searched', 0)
        result = super().action_probabilities_from_view(view, decision_deadline=decision_deadline)
        if view.street == 1:
            accepted = self._stats.get('street_1_searched', 0) > before
            self._stats['flop_searched_decisions' if accepted else 'flop_fallback_decisions'] += 1
        return result

    def _early(self, view, public, reach, blueprint, deadline):
        if view.street != 1:
            raise ValueError('This agent only adds search on the flop')
        from .flop_solver import FlopSolver
        config = self.config
        started = time.monotonic()
        solve_deadline = deadline - finalization_reserve(max(0., deadline-started))
        previous_deadline = self.oracle.deadline
        self.oracle.deadline = solve_deadline
        solver = None
        evaluator = None
        stopped = 'iterations'
        try:
            labels = hand_buckets(view.board_cards, config.early_buckets)
            tree = build_tree(public, self.oracle, reach, labels, blueprint,
                deadline=solve_deadline, buckets=config.early_buckets,
                max_raises=config.flop_max_raises, max_nodes=config.flop_max_nodes)
            samplers = [balanced_sampler(self.game, public, reach, p, labels) for p in (0, 1)]
            # Sample more check/call paths to the depth boundary. This is only
            # a proposal distribution: native p/q corrections retain the target
            # strategy and hidden continuation proposals remain uniform.
            proposals = {}
            for node_id, node in enumerate(tree.nodes):
                if node['kind'] != 'decision':
                    continue
                actions = node['actions']
                mass = config.flop_checkcall_proposal_mass if 1 in actions else 0.
                proposal = np.full(len(actions), (1. - mass) / len(actions))
                if mass:
                    proposal[actions.index(1)] += mass
                proposals[node_id] = proposal
            solver = FlopSolver(tree.nodes, tree.priors, buckets=config.early_buckets,
                threads=config.solver_threads, seed=self.flop_rng.getrandbits(63),
                action_exploration=config.flop_action_exploration,
                public_proposal_priors=proposals,
                max_memory_bytes=config.max_memory_bytes)
            evaluator = BatchedContinuations(self.oracle, tree, seed=self.flop_rng.getrandbits(63),
                repetitions=config.flop_rollouts, deadline=solve_deadline,
                uncertainty_stride=config.flop_uncertainty_stride)
            self._stats['flop_construction_seconds'] += time.monotonic() - started
            for batch in range(config.flop_max_batches):
                try:
                    check(solve_deadline)
                    samples, weights, buckets = [], [], []
                    for i in range(config.flop_samples_per_batch):
                        # Each proposal independently has full target support.
                        # Alternating the balancing seat improves both coverages.
                        state, weight = samplers[(batch+i) % 2].sample(self.flop_rng)
                        samples.append(state)
                        weights.append(weight)
                        buckets.append([int(labels[HAND_INDEX[tuple(sorted(state._cards[2*p:2*p+2]))]])
                                        for p in (0, 1)])
                    requests = solver.prepare(np.asarray(buckets, dtype=np.int32),
                        np.asarray(weights), deadline=solve_deadline)
                    values = evaluator.evaluate(samples, requests, nonce=batch)
                    if not solver.commit(values, deadline=solve_deadline):
                        stopped = 'deadline'
                        break
                    self._stats['flop_completed_batches'] += 1
                    self._stats['flop_sampled_private_deals'] += len(samples)
                except SearchBudgetExpired:
                    solver.discard()
                    stopped = 'deadline'
                    break
            self._stats['flop_stop_' + stopped] += 1
            supported, updates = coverage(solver, tree, config.early_min_updates)
            self._stats['flop_response_coverage_applicable'] += int(bool(tree.response_nodes))
            self._stats['flop_continuation_coverage_applicable'] += int(any(
                n['kind'] == 'boundary' for n in tree.nodes))
            for key, value in supported.items():
                self._stats['flop_' + key + '_coverage_sum'] += value
            actual_index = HAND_INDEX[tuple(sorted(view.hole_cards))]
            self._stats['flop_actual_bucket_updates'] += int(updates[labels[actual_index]])
            if min(supported.values()) < config.early_min_opponent_coverage:
                self._stats['flop_rejected_coverage'] += 1
                return blueprint, False
            if solver.diagnostics()['completed_minibatches'] < config.early_min_updates:
                self._stats['flop_rejected_learning_rounds'] += 1
                return blueprint, False
            learned, actions = solver.strategy(0), tree.nodes[0]['actions']
            rows, actual_weight = {}, 0.
            for index, prior in blueprint.items():
                bucket = int(labels[index])
                count = int(updates[bucket])
                weight = (config.early_max_mixture * count / (count + config.early_prior_updates)
                          if count >= config.early_min_updates else 0.)
                rows[index] = normalise({a: (1-weight)*p + weight*(float(learned[bucket, actions.index(a)])
                    if a in actions else 0.) for a, p in prior.items()})
                if index == actual_index:
                    actual_weight = weight
            self._stats['flop_mixture_sum'] += actual_weight
            return rows, actual_weight > 0
        finally:
            self.oracle.deadline = previous_deadline
            self._stats['flop_compute_seconds'] += time.monotonic() - started
            if evaluator is not None:
                self._stats['flop_rollouts'] += evaluator.rollouts
                self._stats['flop_inference_batches'] += evaluator.inference_batches
                self._stats['flop_unique_payoff_requests'] += evaluator.unique_requests
                self._stats['flop_payoff_mcse_sum'] += evaluator.mcse_sum
                self._stats['flop_payoff_mcse_squared_sum'] += evaluator.mcse_squared_sum
                self._stats['flop_payoff_mcse_count'] += evaluator.mcse_count
            if solver is not None:
                for key, value in solver.diagnostics().items():
                    if isinstance(value, (float, int)):
                        name = 'flop_backend_' + key
                        if 'peak' in key or 'bytes' in key:
                            self._stats[name] = max(self._stats[name], value)
                        else:
                            self._stats[name] += value
                solver.close()
