"""Parallel, stratified continuation search with branch-aware conservative play.

P368 stays frozen. Preflop and the compiled turn/river solver are inherited
unchanged. Flop payoff sampling is unbiased for the existing bilateral P368
continuation game, not for subsequent real-time re-solving. This is an
experimental abstraction without a full-game safety guarantee.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import time
from typing import ClassVar
import numpy as np

from .advanced_search import balanced_sampler, finalization_reserve
from .balanced_flop_admission import branch_certificate, strategy_snapshot
from .balanced_flop_buckets import potential_hand_buckets
from .flop_rollouts import build_tree, check
from .flop_search import FlopSearchConfig, FlopSearchPolicy
from .modicum import HAND_INDEX, normalise
from .search_cfr import SearchBudgetExpired

BALANCED_FLOP_REVISION = 1


@dataclass(frozen=True)
class BalancedFlopSearchConfig(FlopSearchConfig):
    FLOP_BUCKETS: ClassVar[int] = 16
    early_buckets: int = 16
    parallel_rollout_workers: int = 10
    flop_rollouts: int = 2
    flop_public_blueprint_floor: float = .5
    flop_checkcall_proposal_mass: float = 0.
    flop_branch_min_reach: float = .02
    flop_branch_min_coverage: float = .7
    flop_branch_min_ess: float = 8.
    flop_stability_interval: int = 8
    flop_stability_window: int = 3
    flop_stability_tolerance: float = .12
    flop_finalize_seconds: float = 2.

    def __post_init__(self):
        super().__post_init__()
        for name in ('parallel_rollout_workers', 'flop_stability_interval', 'flop_stability_window'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.parallel_rollout_workers > self.solver_threads or self.parallel_rollout_workers > 32:
            raise ValueError('Rollout workers must fit the per-match CPU allocation')
        if self.flop_rollouts != 2:
            raise ValueError('This experiment uses two balanced continuation draws')
        for name in ('flop_branch_min_reach', 'flop_branch_min_coverage', 'flop_stability_tolerance',
                     'flop_public_blueprint_floor'):
            if not math.isfinite(getattr(self, name)) or not 0 < getattr(self, name) < 1:
                raise ValueError(f'{name} must lie strictly between zero and one')
        for name in ('flop_branch_min_ess', 'flop_finalize_seconds'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive')


class _FirstUniform:
    def __init__(self, value, rng):
        self.value, self.rng = value, rng

    def random(self):
        if self.value is None:
            return self.rng.random()
        result, self.value = self.value, None
        return result


def stratified_private_deals(samplers, count, rng, batch):
    """Random-permutation CDF strata separately for each balancing seat.

    Each indexed sample is marginally the original full-support proposal; the
    original exact joint target/proposal ratio remains valid. Correlations
    balance coverage without multiplying one batch into fictitious iterations.
    """
    actors = [(batch + i) % 2 for i in range(count)]
    uniforms = {}
    for actor in (0, 1):
        n = actors.count(actor)
        values = [(i + rng.random()) / n for i in range(n)]
        rng.shuffle(values)
        uniforms[actor] = iter(values)
    return [samplers[actor].sample(_FirstUniform(next(uniforms[actor]), rng)) for actor in actors]


class BalancedFlopSearchPolicy(FlopSearchPolicy):
    def __init__(self, game, blueprint, config=None):
        super().__init__(game, blueprint, config or BalancedFlopSearchConfig())
        self.last_flop_certificate = None

    def _early(self, view, public, reach, blueprint, deadline):
        from .flop_solver import FlopSolver
        from .balanced_flop_rollouts import BalancedContinuations, get_worker_pool
        config, started = self.config, time.monotonic()
        self.last_flop_certificate = None
        # Stop optional sampling early enough to finish support, stability,
        # rows and immutable commitment inside the same caller allowance.
        reserve = min(config.flop_finalize_seconds, max(0., deadline-started) * .15)
        solve_deadline = deadline - max(reserve, finalization_reserve(deadline-started))
        previous_deadline, self.oracle.deadline = self.oracle.deadline, solve_deadline
        solver = evaluator = None
        history = deque(maxlen=config.flop_stability_window + 1)
        completed = 0
        try:
            labels = potential_hand_buckets(view, blueprint, config.early_buckets, deadline=solve_deadline)
            tree = build_tree(public, self.oracle, reach, labels, blueprint,
                deadline=solve_deadline, buckets=config.early_buckets,
                max_raises=config.flop_max_raises, max_nodes=config.flop_max_nodes)
            samplers = [balanced_sampler(self.game, public, reach, p, labels) for p in (0, 1)]
            proposals = {}
            for index, node in enumerate(tree.nodes):
                if node['kind'] != 'decision':
                    continue
                actions = node['actions']
                mass = config.flop_checkcall_proposal_mass if 1 in actions else 0.
                values = np.full(len(actions), (1. - mass) / len(actions))
                if mass:
                    values[actions.index(1)] += mass
                proposals[index] = values
            solver = FlopSolver(tree.nodes, tree.priors, buckets=config.early_buckets,
                threads=config.solver_threads, seed=self.flop_rng.getrandbits(63),
                action_exploration=config.flop_action_exploration,
                public_blueprint_floor=config.flop_public_blueprint_floor,
                public_proposal_priors=proposals, max_memory_bytes=config.max_memory_bytes)
            pool = get_worker_pool(config.parallel_rollout_workers, action_menu=self.game.action_menu,
                                   deadline=solve_deadline)
            evaluator = BalancedContinuations(self.oracle, tree, seed=self.flop_rng.getrandbits(63),
                repetitions=config.flop_rollouts, deadline=solve_deadline,
                workers=config.parallel_rollout_workers, pool=pool,
                uncertainty_stride=config.flop_uncertainty_stride)
            self._stats['flop_construction_seconds'] += time.monotonic() - started
            self._stats['flop_used_buckets_sum'] += len(np.unique(labels[labels >= 0]))
            for batch in range(config.flop_max_batches):
                try:
                    check(solve_deadline)
                    drawn = stratified_private_deals(samplers, config.flop_samples_per_batch, self.flop_rng, batch)
                    samples, weights = zip(*drawn)
                    buckets = [[int(labels[HAND_INDEX[tuple(sorted(state._cards[2*p:2*p+2]))]])
                                for p in (0, 1)] for state in samples]
                    requests = solver.prepare(np.asarray(buckets, dtype=np.int32),
                        np.asarray(weights), deadline=solve_deadline)
                    values = evaluator.evaluate(samples, requests, nonce=batch)
                    if not solver.commit(values, deadline=solve_deadline):
                        break
                    completed += 1
                    self._stats['flop_completed_batches'] += 1
                    self._stats['flop_sampled_private_deals'] += len(samples)
                    if completed % config.flop_stability_interval == 0:
                        history.append(strategy_snapshot(solver, tree))
                        self._stats['flop_stability_checks'] += 1
                except SearchBudgetExpired:
                    solver.discard()
                    break
            self._stats['flop_stop_iterations' if completed == config.flop_max_batches else 'flop_stop_deadline'] += 1
            final_deadline = deadline - finalization_reserve(max(0., deadline-time.monotonic()))
            certificate = branch_certificate(solver, tree, reach, config, history, deadline=final_deadline)
            self.last_flop_certificate = {k: v for k, v in certificate.items()
                if k not in ('current', 'root_ess', 'root_updates', 'root_tv')}
            self._stats['flop_branch_coverage_min_sum'] += certificate['coverage_min']
            self._stats['flop_branch_ess_min_sum'] += certificate['ess_min']
            self._stats['flop_stability_tv_max_sum'] += certificate['tv_max']
            self._stats['flop_consequential_branches'] += len(certificate['branches'])
            self._stats['flop_admission_checks'] += 1
            if not certificate['support_passed']:
                self._stats['flop_rejected_branch_support'] += 1
                return blueprint, False
            if not certificate['stability_passed']:
                self._stats['flop_rejected_stability'] += 1
                return blueprint, False
            if completed < config.early_min_updates:
                self._stats['flop_rejected_learning_rounds'] += 1
                return blueprint, False
            updates, ess, tv = (certificate['root_updates'], certificate['root_ess'], certificate['root_tv'])
            learned, actions = certificate['current']['node', 0], tree.nodes[0]['actions']
            actual_index = HAND_INDEX[tuple(sorted(view.hole_cards))]
            actual_weight, rows = 0., {}
            for index, prior in blueprint.items():
                check(final_deadline)
                bucket = int(labels[index])
                maturity = min(float(updates[bucket]), float(ess[bucket]))
                qualified = (updates[bucket] >= config.early_min_updates and
                    ess[bucket] >= config.flop_branch_min_ess and tv[bucket] <= config.flop_stability_tolerance)
                weight = config.early_max_mixture * maturity / (maturity + config.early_prior_updates) if qualified else 0.
                rows[index] = normalise({a: (1-weight)*p + weight*(float(learned[bucket, actions.index(a)])
                    if a in actions else 0.) for a, p in prior.items()})
                if index == actual_index:
                    actual_weight = weight
                    self._stats['flop_actual_bucket_updates'] += int(updates[bucket])
                    self._stats['flop_actual_bucket_ess'] += float(ess[bucket])
            self._stats['flop_mixture_sum'] += actual_weight
            self._stats['flop_accepted' if actual_weight else 'flop_rejected_actual_support'] += 1
            return rows, actual_weight > 0
        finally:
            self.oracle.deadline = previous_deadline
            self._stats['flop_compute_seconds'] += time.monotonic() - started
            if evaluator is not None:
                for name in ('rollouts', 'inference_batches', 'unique_requests', 'mcse_count',
                             'mcse_sum', 'mcse_squared_sum'):
                    key = {'unique_requests': 'unique_payoff_requests', 'mcse_count': 'payoff_mcse_count',
                           'mcse_sum': 'payoff_mcse_sum', 'mcse_squared_sum': 'payoff_mcse_squared_sum'}.get(name, name)
                    self._stats['flop_' + key] += getattr(evaluator, name, 0)
                if hasattr(evaluator, 'diagnostics'):
                    for name, value in evaluator.diagnostics().items():
                        if isinstance(value, (float, int)):
                            key = 'flop_rollout_' + name
                            if 'peak' in name:
                                self._stats[key] = max(self._stats[key], value)
                            else:
                                self._stats[key] += value
            if solver is not None:
                for name, value in solver.diagnostics().items():
                    if isinstance(value, (float, int)):
                        key = 'flop_backend_' + name
                        if 'peak' in name or 'bytes' in name:
                            self._stats[key] = max(self._stats[key], value)
                        else:
                            self._stats[key] += value
                solver.close()
