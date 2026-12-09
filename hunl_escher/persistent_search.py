"""Persistent, native-action turn/river re-solving around a frozen blueprint.

Live inputs are DecisionViews only. The street root and every replayed world
are public; no live opponent cards or future board are available to search.
This is an unsafe finite betting abstraction, not a full-game safety result.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import math
import random
import time

import numpy as np

from .advanced_search import AdvancedSearchConfig, finalization_reserve
from .modicum import (BlueprintOracle, HANDS, HAND_ARRAY, HAND_INDEX,
                      native_from_code, normalise, public_context, rebuild_public)
from .range_search import RangeSearchLimit
from .search_cfr import SearchBudgetExpired
from .slumbot_search_policy import SlumbotCommittedBeliefs


PERSISTENT_SEARCH_REVISION = 1


def native_probabilities(view, probabilities):
    """Translate the frozen checkpoint's menu without changing its network."""
    result = {}
    for action, probability in probabilities.items():
        if not 0 <= action < len(view.native_actions) or view.native_actions[action] is None:
            if probability:
                raise ValueError('Blueprint assigned mass to an illegal menu action')
            continue
        native = int(view.native_actions[action])
        result[native] = result.get(native, 0.) + probability
    return normalise(result)


@dataclass(frozen=True)
class PersistentSearchConfig(AdvancedSearchConfig):
    seed: int = 20261209
    max_decision_seconds: float = 30.
    threads: int = 4
    late_max_nodes: int = 131072
    late_future_max_raises: int = 1
    warm_start_weight: int = 15
    warm_start_seconds: float = 2.
    refinement_seconds: float = 2.
    refinement_threshold_bb: float = .02
    refinement_fractions: tuple = (1 / 3, .75, 1.5)
    refinement_max_candidates: int = 3

    def __post_init__(self):
        super().__post_init__()
        if self.early_search_enabled:
            raise ValueError('Persistent experiment retains the blueprint on early streets')
        for name in ('threads', 'late_future_max_raises', 'warm_start_weight', 'refinement_max_candidates'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('warm_start_seconds', 'refinement_seconds', 'refinement_threshold_bb'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if (not self.refinement_fractions or any(not math.isfinite(x) or x <= 0
                                               for x in self.refinement_fractions)):
            raise ValueError('refinement_fractions must be positive and finite')


class NativeCommittedBeliefs(SlumbotCommittedBeliefs):
    """Own commitments are exact native distributions, opponents use P368.

Only opponent observations outside the frozen menu use the documented log-pot
interpolation. An actually played search size never uses that approximation.
"""
    def commit_native(self, view, rows, actual):
        context = public_context(view)
        if context in self.observed_policies:
            raise ValueError('Cannot rewrite an observed action')
        actual = normalise(actual)
        policies = {} if rows is None else {HANDS[i]: normalise(p) for i, p in rows.items()}
        hand = tuple(sorted(view.hole_cards))
        if rows is not None and policies.get(hand) != actual:
            raise ValueError('Played policy differs from committed all-hand policy')
        policies[hand] = actual
        self.committed_policies[context] = self._freeze(policies)
        self.own_contexts.add(context)
        self.likelihood_cache = {k: v for k, v in self.likelihood_cache.items() if k[0] != context}

    def native_rows(self, view):
        context = public_context(view)
        snapshot = self.observed_policies.get(context, self.committed_policies.get(context, {}))
        indices = np.flatnonzero(~np.isin(HAND_ARRAY, view.board_cards).any(axis=1))
        missing = [i for i in indices if HANDS[i] not in snapshot]
        predictions = self.oracle.many([replace(view, hole_cards=HANDS[i]) for i in missing])
        rows = {i: native_probabilities(view, p) for i, p in zip(missing, predictions)}
        rows.update({i: dict(snapshot[HANDS[i]]) for i in indices if HANDS[i] in snapshot})
        return rows

    def likelihood(self, view, native):
        context = public_context(view)
        if context not in self.own_contexts:
            return super().likelihood(view, native)
        key = (context, native)
        if key not in self.likelihood_cache:
            values = np.zeros(len(HANDS))
            for index, row in self.native_rows(view).items():
                values[index] = row.get(native, 0.)
            values.flags.writeable = False
            self.likelihood_cache[key] = values
        return self.likelihood_cache[key]


def street_prefix(view):
    if view.street not in (2, 3):
        raise ValueError('Late-street root required')
    return max(i for i, code in enumerate(view.public_history) if code == 0) + 1


def _matrix(rows):
    actions = tuple(sorted({a for row in rows.values() for a in row}))
    array = np.zeros((len(HANDS), len(actions)))
    for index, row in rows.items():
        array[index] = [row.get(a, 0.) for a in actions]
    return actions, array


class PersistentSearchPolicy:
    """Explicit native-action interface, never confused with learner menu IDs."""
    def __init__(self, game, blueprint, config=None):
        self.game, self.blueprint = game, blueprint
        self.config = config or PersistentSearchConfig()
        self.rng = random.Random(self.config.seed)
        self._stats = Counter()
        self.reset_hand()

    def reset_hand(self):
        previous = getattr(self, 'beliefs', None)
        if previous is not None:
            self._stats.update(previous.diagnostics())
        previous_solver = getattr(self, 'solver', None)
        if previous_solver is not None and hasattr(previous_solver, 'close'):
            previous_solver.close()
        self.oracle = BlueprintOracle(self.blueprint, self.config.policy_cache_size)
        self.beliefs = NativeCommittedBeliefs(self.game, self.oracle, self.config.range_floor)
        self.hero, self.hand, self.last_history = None, None, ()
        self.solver, self.root_identity = None, None
        self.shared_cache = {}
        self._solver_timings = {}
        self.last_rows = None

    def diagnostics(self):
        result = Counter(self._stats)
        result.update(self.beliefs.diagnostics())
        return dict(result)

    def close(self):
        if self.solver is not None and hasattr(self.solver, 'close'):
            self.solver.close()

    def native_action_probabilities(self, state, *, decision_deadline=None):
        return self.native_action_probabilities_from_view(state.decision_view(),
                                                          decision_deadline=decision_deadline)

    def _early_solve(self, view, deadline):
        """Extension point; the persistent-only control retains P368 exactly."""
        self._stats['blueprint_street_decisions'] += 1
        return None

    def _root(self, view):
        stop = street_prefix(view)
        public, reach = self.beliefs.at(view, stop=stop)
        root = public.clone()
        required, fixed = {}, {}
        # The street root is before the first betting action on this board.
        # Own rows stay frozen across re-solves; opponents' rows remain free.
        for code in view.public_history[stop:]:
            self.oracle.check_budget()
            if code == 0:
                raise ValueError('Street-root replay unexpectedly crossed public chance')
            earlier = public.decision_view()
            context = public_context(earlier)
            action = native_from_code(code)
            required.setdefault(context, set()).add(action)
            if context in self.beliefs.own_contexts:
                fixed[context] = _matrix(self.beliefs.native_rows(earlier))
                required[context].update(fixed[context][0])
            public.apply_native_action(action)
        if public_context(public.decision_view()) != public_context(view):
            raise ValueError('Street root does not reconstruct the current public decision')
        return root, reach, fixed, required

    def _mature(self, solver, view, context):
        stats = solver.diagnostics()
        if stats.get('stopped_reason') == 'nonfinite_update':
            self._stats['rejected_nonfinite'] += 1
            return False
        minimum = self.config.turn_min_iterations if view.street == 2 else self.config.late_min_iterations
        node = solver.nodes.get(context)
        if stats['iterations'] < minimum or node is None or node.average_sweeps < 1:
            self._stats['rejected_iterations'] += 1
            return False
        if view.street == 2:
            counts = list(stats['turn_board_counts'].values())
            if (stats['turn_distinct_boards'] < self.config.late_min_board_samples or not counts
                    or min(counts) < self.config.turn_min_updates_per_board):
                self._stats['rejected_board_coverage'] += 1
                return False
        # A free opponent may assign zero probability to its observed action
        # in this restricted game. Sweep counts alone do not certify learning
        # at such a branch. Trace the actual public path, without conditioning
        # on either player's actual private cards, and reject zero joint mass.
        reach = solver.reach.copy()
        branch = solver.root
        for code in view.public_history[len(branch.history):]:
            if code == 0:
                raise ValueError('Current-round validation crossed a chance event')
            actions, probabilities = solver.policy_at(branch.context)
            native = native_from_code(code)
            reach[branch.player] *= probabilities[:, actions.index(native)]
            branch = branch.children[native]
        if branch.context != context:
            raise ValueError('Learned public path differs from the actual observation')
        kernel = solver.kernels[tuple(view.board_cards)]
        joint = float(reach[0] @ kernel.compatible_mass(reach[1]))
        if not math.isfinite(joint) or joint <= 0:
            self._stats['rejected_zero_public_reach'] += 1
            return False
        return True

    def _candidates(self, view):
        # River admission is an exact response calculation. A single sampled
        # turn card is not enough evidence for selecting a new pre-river bet.
        if view.street != 3 or view.min_raise_to is None:
            return []
        pot_after_call = view.pot + view.to_call
        amounts = {int(max(view.contributions) + math.floor(f * pot_after_call + .5))
                   for f in self.config.refinement_fractions}
        return sorted(a for a in amounts if view.min_raise_to <= a <= view.max_raise_to
                      and a not in view.native_actions)[:self.config.refinement_max_candidates]

    def _certificate(self, solver, deadline):
        certificate = solver.river_certificate(deadline=deadline)
        if certificate is None or certificate['search_nash_conv_bb'] > (
                certificate['blueprint_nash_conv_bb'] + self.config.river_certificate_tolerance_bb):
            return None
        return certificate

    def _record_solver(self):
        """Additive snapshot diagnostics remain interpretable across hands."""
        if self.solver is None:
            return
        stats = self.solver.diagnostics()
        self._stats['solver_snapshot_count'] += 1
        for field in ('iterations', 'public_samples', 'decision_nodes', 'tree_nodes',
                      'table_bytes', 'reused_policy_nodes', 'turn_distinct_boards',
                      'turn_board_min_sweeps', 'turn_board_mean_sweeps'):
            value = stats.get(field, 0)
            if isinstance(value, (int, float)) and math.isfinite(value):
                self._stats['solver_snapshot_' + field + '_sum'] += value
        self._stats['solver_warm_start_' + stats.get('warm_start_status', 'unknown')] += 1
        for field in ('kernels', 'blueprint', 'neural_public_boards'):
            self._stats['solver_snapshot_' + field + '_cache_entries_sum'] += len(
                self.shared_cache.get(field, {}))
        token = (id(self.solver), self.root_identity)
        previous = self._solver_timings.get(token, {})
        for field in ('tree_preparation_seconds', 'traversal_seconds'):
            value = stats.get(field, 0.)
            if math.isfinite(value):
                self._stats['solver_' + field] += max(0., value - previous.get(field, 0.))
        self._solver_timings[token] = {field: stats.get(field, 0.) for field in
                                      ('tree_preparation_seconds', 'traversal_seconds')}

    def _solve(self, view, deadline):
        from .persistent_range_search import PersistentRangeSearch
        root, reach, fixed, required = self._root(view)
        context = public_context(view)
        indices = np.flatnonzero(~np.isin(HAND_ARRAY, view.board_cards).any(axis=1))
        # Keep this decision's full blueprint in local memory. Future-node
        # inference may evict its oracle cache entries while the solver runs.
        priors = self.oracle.many([replace(view, hole_cards=HANDS[i]) for i in indices])
        identity = public_context(root.decision_view())
        finish = finalization_reserve(max(0., deadline - time.monotonic()))
        certificate_time = min(1., self.config.max_decision_seconds * .1) if view.street == 3 else 0.
        solve_deadline = deadline - finish - certificate_time
        self.oracle.deadline = solve_deadline
        reused = self.solver is not None and self.root_identity == identity
        if reused:
            prior = self.solver.policies()
            self.solver.rebase(reach, fixed, deadline=solve_deadline, policy_prior=prior,
                               required_actions=required)
            self._stats['reused_street_trees'] += 1
        else:
            prior = self.solver.policies() if self.solver is not None else None
            if self.solver is not None and hasattr(self.solver, 'close'):
                self.solver.close()
            self.solver = None
            solver = PersistentRangeSearch(self.game, root, reach, self.oracle,
                seed=self.rng.getrandbits(64), max_raises=self.config.late_max_raises,
                max_nodes=self.config.late_max_nodes, average_delay=self.config.late_average_delay,
                deadline=solve_deadline, fixed_policies=fixed, policy_prior=prior,
                shared_cache=self.shared_cache, required_actions=required,
                future_max_raises=self.config.late_future_max_raises,
                threads=self.config.threads, warm_start_weight=self.config.warm_start_weight)
            self.solver, self.root_identity = solver, identity
            self._stats['new_street_trees'] += 1
        solver = self.solver
        # Deadline failures during a warm start must leave an intact prior.
        warm_deadline = min(solve_deadline, time.monotonic() + self.config.warm_start_seconds)
        try:
            solver.warm_start(deadline=warm_deadline)
        except SearchBudgetExpired:
            self._stats['warm_start_time_limit'] += 1
        self.oracle.deadline = solve_deadline
        # First secure a mature candidate; refinement cannot consume its time.
        candidates = self._candidates(view)
        refine_budget = (min(self.config.refinement_seconds,
                             max(0., solve_deadline - time.monotonic()) * .2)
                         if candidates else 0.)
        stats = solver.advance(self.config.late_iterations,
                               deadline=solve_deadline - refine_budget)
        self._stats['late_completed_iterations'] += stats['iterations']
        self._stats['late_stop_' + stats['stopped_reason']] += 1
        if not self._mature(solver, view, context):
            return None
        actions, learned = solver.policy_at(context)
        saved_rows = (actions, learned.copy(), stats['iterations'])
        certificate = None
        if view.street == 3:
            self.oracle.deadline = deadline - finish
            certificate = self._certificate(solver, deadline - finish)
            if certificate is None:
                self._stats['river_rejected_certificate'] += 1
                return None
        # Candidate branches are admitted using a public-range response score,
        # never selected just because they suit the live private hand.
        if candidates and refine_budget > 0 and time.monotonic() < solve_deadline:
            try:
                refinement = solver.refine(context, candidates,
                    threshold_bb=self.config.refinement_threshold_bb, deadline=solve_deadline)
                self._stats['refinement_attempts'] += 1
                self._stats['refinement_' + refinement['status']] += 1
                self._stats['refinement_candidates_scored'] += len(refinement.get('candidates', []))
                self._stats['refinement_actions_admitted'] += len(refinement.get('admitted', []))
                # Added branches require fresh learning before being deployed.
                remaining = max(0, self.config.late_iterations - solver.iterations)
                solver.advance(remaining or self.config.late_min_iterations,
                               deadline=solve_deadline)
                if self._mature(solver, view, context):
                    refined_certificate = self._certificate(solver, deadline - finish)
                    if refined_certificate is not None:
                        actions, learned = solver.policy_at(context)
                        saved_rows = (actions, learned.copy(), solver.iterations)
                        certificate = refined_certificate
                        self._stats['refinement_validated_policy_used'] += 1
                    else:
                        self._stats['refinement_retained_certified_incumbent'] += 1
                else:
                    self._stats['refinement_retained_certified_incumbent'] += 1
            except (SearchBudgetExpired, RangeSearchLimit):
                self._stats['refinement_budget_stop'] += 1
        self.oracle.deadline = deadline - finish
        if view.street == 3:
            self._stats['river_certificate_count'] += 1
            self._stats['river_search_nash_conv_bb_sum'] += certificate['search_nash_conv_bb']
        actions, learned, iterations = saved_rows
        weight = self.config.late_max_mixture * iterations / (iterations + self.config.late_prior_iterations)
        rows = {}
        for index, menu_prior in zip(indices, priors):
            prior = native_probabilities(view, menu_prior)
            row = {a: (1-weight)*p for a, p in prior.items()}
            for j, action in enumerate(actions):
                row[action] = row.get(action, 0.) + weight * float(learned[index, j])
            rows[index] = normalise(row)
        self._stats['late_all_hand_decision_updates'] += iterations * len(indices)
        return rows

    def native_action_probabilities_from_view(self, view, *, decision_deadline=None):
        if view.actor != view.player:
            raise ValueError('Search requires the acting player observation')
        if decision_deadline is not None and not math.isfinite(decision_deadline):
            raise ValueError('decision_deadline must be finite')
        if self.hero is not None and (self.hero != view.actor
                or self.hand != tuple(sorted(view.hole_cards))
                or view.public_history[:len(self.last_history)] != self.last_history):
            self.reset_hand()
        self.hero, self.hand = view.actor, tuple(sorted(view.hole_cards))
        started = time.monotonic()
        deadline = min(started + self.config.max_decision_seconds,
                       decision_deadline if decision_deadline is not None else math.inf)
        self._stats['decisions'] += 1
        self._stats[f'street_{view.street}_decisions'] += 1
        self.beliefs.observe(view)
        fallback = native_probabilities(view, self.oracle.probabilities(view))
        rows = None
        try:
            self.oracle.deadline = deadline
            if view.street < 2:
                rows = self._early_solve(view, deadline)
            else:
                self.oracle.check_budget()
                rows = self._solve(view, deadline)
        except SearchBudgetExpired:
            self._stats['stop_time_limit'] += 1
        except RangeSearchLimit:
            self._stats['stop_structural_limit'] += 1
        finally:
            self.oracle.deadline = None
            if view.street >= 2:
                self._record_solver()
        if rows is not None and time.monotonic() >= deadline:
            rows = None
            self._stats['stop_finalization_time_limit'] += 1
        actual = fallback if rows is None else rows[HAND_INDEX[self.hand]]
        self.beliefs.commit_native(view, rows, actual)
        if rows is not None and time.monotonic() >= deadline:
            rows, actual = None, fallback
            self.beliefs.commit_native(view, rows, actual)
            self._stats['stop_finalization_time_limit'] += 1
        self.last_rows, self.last_history = rows, view.public_history
        if view.street >= 2:
            self._stats['searched_decisions' if rows is not None else 'fallback_decisions'] += 1
        self._stats[f'street_{view.street}_searched'] += int(rows is not None)
        self._stats['decision_seconds'] += time.monotonic() - started
        return actual


PersistentSearch = PersistentSearchPolicy
