"""Bounded preflop search added to the frozen combined balanced-flop agent.

The dedicated preflop solver uses all 169 rank/suited classes, exact combo
sampling, bilateral continuations and independent live admission. Preparation
supplies priors and exact-card payoff estimates, never fictitious live visits.
All postflop methods and RNG streams are inherited unchanged.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import math
import random
import time
from types import SimpleNamespace
import numpy as np
from .advanced_search import balanced_sampler, finalization_reserve, hand_buckets
from .balanced_flop_admission import branch_certificate, strategy_snapshot
from .balanced_flop_search import stratified_private_deals
from .combined_balanced_flop_search import CombinedBalancedFlopConfig, CombinedBalancedFlopPolicy
from .flop_rollouts import check
from .modicum import HAND_INDEX, normalise
from .search_cfr import SearchBudgetExpired
from .preflop_artifacts import FrozenArtifacts, DebiasedContinuations, policy_snapshots, normalized_reach
from .preflop_search_config import PREFLOP_DEFAULTS


@dataclass(frozen=True)
class PreflopSearchConfig(CombinedBalancedFlopConfig):
    preflop_artifact_directory: str = ""
    preflop_buckets: int = 169
    preflop_samples_per_batch: int = 96
    preflop_max_batches: int = 1048576
    preflop_max_nodes: int = 1024
    preflop_max_raises: int = 2
    preflop_finalize_seconds: float = 2.
    preflop_warm_start_weight: float = .5
    preflop_cache_max_se_bb: float = 2.
    preflop_cache_min_samples: int = 64
    preflop_cache_audit_fraction: float = .25

    def __post_init__(self):
        super().__post_init__()
        if self.preflop_buckets != 169:
            raise ValueError('The preflop abstraction has 169 starting-hand classes')
        for name in ('preflop_samples_per_batch', 'preflop_max_batches', 'preflop_max_nodes',
                     'preflop_max_raises', 'preflop_cache_min_samples'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(name + ' must be a positive integer')
        if self.preflop_samples_per_batch > 1024 or self.preflop_max_nodes > 100000:
            raise ValueError('Preflop structural allocation exceeded')
        for name in ('preflop_finalize_seconds', 'preflop_cache_max_se_bb'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(name + ' must be finite and positive')
        for name in ('preflop_warm_start_weight', 'preflop_cache_audit_fraction'):
            if not math.isfinite(getattr(self, name)) or not 0 < getattr(self, name) <= 1:
                raise ValueError(name + ' must be in (0,1]')
        if not isinstance(self.preflop_artifact_directory, str):
            raise ValueError('Artifact directory must be a string')


class PreflopSearchPolicy(CombinedBalancedFlopPolicy):
    def __init__(self, game, blueprint, config=None, *, preparation_cells=None):
        config = config or PreflopSearchConfig()
        if not config.preflop_artifact_directory and preparation_cells is None:
            raise ValueError('Validated preflop preparation is required before scoring')
        self.artifacts = FrozenArtifacts(config.preflop_artifact_directory) if config.preflop_artifact_directory else None
        self.preparation_cells = preparation_cells
        self.last_preparation_priors = {}
        self.last_preparation_solution = None
        self.preflop_rng = random.Random(config.seed ^ 0xA11CE169)
        super().__init__(game, blueprint, config)

    def _preflop_config(self):
        return SimpleNamespace(**dict(vars(self.config), early_buckets=169))

    def reset_hand(self):
        super().reset_hand()
        self.last_preflop_certificate = None

    def _search_enabled_for_street(self, street):
        return True

    def _early(self, view, public, reach, blueprint, deadline):
        if view.street == 0:
            solution = self.artifacts.matching_solution(view, reach) if self.artifacts is not None else None
            if solution is not None:
                return self._reuse_solution(view, solution, blueprint, deadline)
            return self._solve_preflop(view, public, reach, blueprint, deadline)
        return super()._early(view, public, reach, blueprint, deadline)

    def _reuse_solution(self, view, solution, blueprint, deadline):
        """Reuse a solved game only at its identical public belief, never old regrets."""
        config, labels = self.config, hand_buckets(())
        self.last_preflop_certificate = dict(solution['certificate'], source='prepared_exact_belief',
            exact_belief_match=True, artifact_manifest_sha256=self.artifacts.manifest_sha256,
            completed_batches=solution['completed_batches'])
        self._stats['preflop_reused_certified_search'] += 1
        self._stats['preflop_preparation_completed_batches'] += solution['completed_batches']
        self._stats['preflop_admission_checks'] += 1
        self._stats['preflop_branch_coverage_min_sum'] += solution['certificate']['coverage_min']
        self._stats['preflop_branch_ess_min_sum'] += solution['certificate']['ess_min']
        self._stats['preflop_stability_tv_max_sum'] += solution['certificate']['tv_max']
        actual = HAND_INDEX[tuple(sorted(view.hole_cards))]
        rows, actual_weight = {}, 0.
        for index, prior in blueprint.items():
            check(deadline-finalization_reserve(max(0.,deadline-time.monotonic())))
            bucket = int(labels[index])
            updates, ess, tv = (solution[key][bucket] for key in ('root_updates','root_ess','root_tv'))
            mature = min(updates, ess)
            qualified = updates >= config.early_min_updates and ess >= config.flop_branch_min_ess and tv <= config.flop_stability_tolerance
            weight = config.early_max_mixture*mature/(mature+config.early_prior_updates) if qualified else 0.
            learned = dict(zip(solution['actions'], solution['strategy'][bucket]))
            rows[index] = normalise({a:(1-weight)*p+weight*learned.get(a,0.) for a,p in prior.items()})
            if index == actual:
                actual_weight = weight
                self._stats['preflop_actual_class_updates'] += updates
                self._stats['preflop_actual_class_ess'] += ess
        self._stats['preflop_mixture_sum'] += actual_weight
        self._stats['preflop_accepted' if actual_weight else 'preflop_rejected_actual_support'] += 1
        return rows, actual_weight > 0

    def action_probabilities_from_view(self, view, *, decision_deadline=None):
        self.last_preflop_certificate = None
        before = self._stats.get('street_0_searched', 0)
        result = super().action_probabilities_from_view(view, decision_deadline=decision_deadline)
        if view.street == 0:
            applied = self._stats.get('street_0_searched', 0) > before
            self._stats['preflop_searched_decisions' if applied else 'preflop_fallback_decisions'] += 1
        return result

    def _solve_preflop(self, view, public, reach, blueprint, deadline):
        from .flop_solver import FlopSolver
        from .preflop_rollouts import PreflopContinuations, get_worker_pool, build_tree
        config, started = self._preflop_config(), time.monotonic()
        self.last_preflop_certificate = None
        # Stop optional sampling early enough to finish support, stability,
        # rows and immutable commitment inside the same caller allowance.
        reserve = min(config.preflop_finalize_seconds, max(0., deadline-started) * .15)
        solve_deadline = deadline - max(reserve, finalization_reserve(deadline-started))
        previous_deadline, self.oracle.deadline = self.oracle.deadline, solve_deadline
        solver = evaluator = wrapper = None
        history = deque(maxlen=config.flop_stability_window + 1)
        completed = 0
        try:
            labels = hand_buckets((), 128)
            tree = build_tree(public, self.oracle, reach, labels, blueprint,
                deadline=solve_deadline, buckets=config.early_buckets,
                max_raises=config.preflop_max_raises, max_nodes=config.preflop_max_nodes)
            if self.artifacts is not None:
                self._stats['preflop_warm_started_tables'] += self.artifacts.initialize(
                    tree, public, weight=config.preflop_warm_start_weight)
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
                threads=config.solver_threads, seed=self.preflop_rng.getrandbits(63),
                action_exploration=config.flop_action_exploration,
                public_blueprint_floor=config.flop_public_blueprint_floor,
                public_proposal_priors=proposals, max_memory_bytes=config.max_memory_bytes)
            pool = get_worker_pool(config.parallel_rollout_workers, action_menu=self.game.action_menu,
                                   deadline=solve_deadline)
            evaluator = PreflopContinuations(self.oracle, tree, seed=self.preflop_rng.getrandbits(63),
                repetitions=config.flop_rollouts, deadline=solve_deadline,
                workers=config.parallel_rollout_workers, pool=pool,
                uncertainty_stride=config.flop_uncertainty_stride)
            wrapper = (DebiasedContinuations(evaluator, self.artifacts, config, seed=self.preflop_rng.getrandbits(63))
                       if self.artifacts is not None else evaluator)
            self._stats['preflop_construction_seconds'] += time.monotonic() - started
            self._stats['preflop_used_buckets_sum'] += len(np.unique(labels[labels >= 0]))
            for batch in range(config.preflop_max_batches):
                try:
                    check(solve_deadline)
                    drawn = stratified_private_deals(samplers, config.preflop_samples_per_batch, self.preflop_rng, batch)
                    samples, weights = zip(*drawn)
                    buckets = [[int(labels[HAND_INDEX[tuple(sorted(state._cards[2*p:2*p+2]))]])
                                for p in (0, 1)] for state in samples]
                    requests = solver.prepare(np.asarray(buckets, dtype=np.int32),
                        np.asarray(weights), deadline=solve_deadline)
                    if self.preparation_cells is not None:
                        self.preparation_cells.observe(samples, tree, requests)
                    values = wrapper.evaluate(samples, requests, nonce=batch)
                    if not solver.commit(values, deadline=solve_deadline):
                        break
                    completed += 1
                    self._stats['preflop_completed_batches'] += 1
                    self._stats['preflop_sampled_private_deals'] += len(samples)
                    if completed % config.flop_stability_interval == 0:
                        history.append(strategy_snapshot(solver, tree))
                        self._stats['preflop_stability_checks'] += 1
                except SearchBudgetExpired:
                    solver.discard()
                    break
            self._stats['preflop_stop_iterations' if completed == config.preflop_max_batches else 'preflop_stop_deadline'] += 1
            final_deadline = deadline - finalization_reserve(max(0., deadline-time.monotonic()))
            if self.preparation_cells is not None and completed:
                self.last_preparation_priors = policy_snapshots(tree, solver, public)
            certificate = branch_certificate(solver, tree, reach, config, history, deadline=final_deadline)
            self.last_preflop_certificate = {k: v for k, v in certificate.items()
                if k not in ('current', 'root_ess', 'root_updates', 'root_tv')}
            self.last_preflop_certificate.update(source='fresh', completed_batches=completed)
            if self.preparation_cells is not None and certificate['support_passed'] and certificate['stability_passed'] and completed >= config.early_min_updates:
                self.last_preparation_solution = dict(revision=1, actor=view.actor,
                    legal_actions=[i for i, yes in enumerate(view.legal_mask) if yes],
                    actions=tree.nodes[0]['actions'], strategy=certificate['current']['node',0].tolist(),
                    reach=normalized_reach(reach).tolist(), completed_batches=completed,
                    root_updates=certificate['root_updates'].tolist(), root_ess=certificate['root_ess'].tolist(),
                    root_tv=certificate['root_tv'].tolist(), certificate=dict(self.last_preflop_certificate))
            self._stats['preflop_branch_coverage_min_sum'] += certificate['coverage_min']
            self._stats['preflop_branch_ess_min_sum'] += certificate['ess_min']
            self._stats['preflop_stability_tv_max_sum'] += certificate['tv_max']
            self._stats['preflop_consequential_branches'] += len(certificate['branches'])
            self._stats['preflop_admission_checks'] += 1
            if not certificate['support_passed']:
                self._stats['preflop_rejected_branch_support'] += 1
                return blueprint, False
            if not certificate['stability_passed']:
                self._stats['preflop_rejected_stability'] += 1
                return blueprint, False
            if completed < config.early_min_updates:
                self._stats['preflop_rejected_learning_rounds'] += 1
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
                    self._stats['preflop_actual_class_updates'] += int(updates[bucket])
                    self._stats['preflop_actual_class_ess'] += float(ess[bucket])
            self._stats['preflop_mixture_sum'] += actual_weight
            self._stats['preflop_accepted' if actual_weight else 'preflop_rejected_actual_support'] += 1
            return rows, actual_weight > 0
        finally:
            self.oracle.deadline = previous_deadline
            self._stats['preflop_compute_seconds'] += time.monotonic() - started
            if evaluator is not None:
                for name in ('rollouts', 'inference_batches', 'unique_requests', 'mcse_count',
                             'mcse_sum', 'mcse_squared_sum'):
                    key = {'unique_requests': 'unique_payoff_requests', 'mcse_count': 'payoff_mcse_count',
                           'mcse_sum': 'payoff_mcse_sum', 'mcse_squared_sum': 'payoff_mcse_squared_sum'}.get(name, name)
                    self._stats['preflop_' + key] += getattr(evaluator, name, 0)
                if hasattr(evaluator, 'diagnostics'):
                    for name, value in evaluator.diagnostics().items():
                        if isinstance(value, (float, int)):
                            key = 'preflop_rollout_' + name
                            if 'peak' in name:
                                self._stats[key] = max(self._stats[key], value)
                            else:
                                self._stats[key] += value
            if isinstance(wrapper, DebiasedContinuations):
                for name, value in wrapper.diagnostics().items():
                    self._stats['preflop_' + name] += value
            if solver is not None:
                for name, value in solver.diagnostics().items():
                    if isinstance(value, (float, int)):
                        key = 'preflop_backend_' + name
                        if 'peak' in name or 'bytes' in name:
                            self._stats[key] = max(self._stats[key], value)
                        else:
                            self._stats[key] += value
                solver.close()
