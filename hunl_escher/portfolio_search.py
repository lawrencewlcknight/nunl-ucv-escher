"""Learned bilateral early search with the unchanged persistent late engine.

All private holdings are updated together. Learned boundary utilities are an
approximation: restricted-game certificates are diagnostics, not full-game
exploitability guarantees. Only independently validated artifacts may be used
by the production evaluator.
"""
from dataclasses import dataclass, replace
import math
import time

import numpy as np

from .advanced_search import finalization_reserve
from .modicum import HANDS, HAND_ARRAY, native_from_code, normalise, public_context
from .persistent_search import (PersistentSearchConfig, PersistentSearchPolicy,
                                native_probabilities, _matrix)


PORTFOLIO_SEARCH_REVISION = 1


@dataclass(frozen=True)
class PortfolioSearchConfig(PersistentSearchConfig):
    portfolio_iterations: int = 2048
    portfolio_min_iterations: int = 64
    portfolio_average_delay: int = 16
    portfolio_max_raises: int = 2
    portfolio_max_nodes: int = 4096
    portfolio_prior_iterations: int = 64
    portfolio_max_mixture: float = .75

    def __post_init__(self):
        super().__post_init__()
        for name in ('portfolio_iterations', 'portfolio_min_iterations',
                     'portfolio_max_raises', 'portfolio_max_nodes', 'portfolio_prior_iterations'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(name + ' must be a positive integer')
        if (type(self.portfolio_average_delay) is not int or self.portfolio_average_delay < 0
                or self.portfolio_min_iterations <= self.portfolio_average_delay
                or self.portfolio_iterations < self.portfolio_min_iterations):
            raise ValueError('Invalid portfolio averaging/maturity settings')
        if not math.isfinite(self.portfolio_max_mixture) or not 0 < self.portfolio_max_mixture <= 1:
            raise ValueError('Invalid portfolio mixture')


class PortfolioSearchPolicy(PersistentSearchPolicy):
    def __init__(self, game, blueprint, portfolio, payoff, config=None):
        if tuple(portfolio.sizes) != tuple(payoff.choices):
            raise ValueError('Continuation policies and payoff choices differ')
        self.portfolio, self.payoff = portfolio, payoff
        self.early_solver = None
        self.early_identity = None
        super().__init__(game, blueprint, config or PortfolioSearchConfig())

    def reset_hand(self):
        self.early_solver, self.early_identity = None, None
        super().reset_hand()

    def _early_root(self, view):
        stop = max(i for i, code in enumerate(view.public_history) if code == 0) + 1
        public, reach = self.beliefs.at(view, stop=stop)
        root, fixed, required = public.clone(), {}, {}
        for code in view.public_history[stop:]:
            self.oracle.check_budget()
            if code == 0:
                raise ValueError('Early round replay crossed public chance')
            earlier = public.decision_view()
            context = public_context(earlier)
            native = native_from_code(code)
            required.setdefault(context, set()).add(native)
            if context in self.beliefs.own_contexts:
                fixed[context] = _matrix(self.beliefs.native_rows(earlier))
                required[context].update(fixed[context][0])
            public.apply_native_action(native)
        if public_context(public.decision_view()) != public_context(view):
            raise ValueError('Early round root does not reconstruct current decision')
        return root, reach, fixed, required

    def _early_solve(self, view, deadline):
        from .portfolio_range_search import PortfolioRangeSearch
        self._stats['early_search_attempts'] += 1
        finish = finalization_reserve(self.config.max_decision_seconds)
        solve_deadline = deadline - finish
        self.oracle.deadline = solve_deadline
        root, reach, fixed, required = self._early_root(view)
        identity = (view.board_cards, root._public_history)
        prior = (self.early_solver.policies() if self.early_identity == identity
                 and self.early_solver is not None else None)
        solver = PortfolioRangeSearch(self.game, root, reach, self.oracle, self.payoff,
            max_raises=self.config.portfolio_max_raises, max_nodes=self.config.portfolio_max_nodes,
            average_delay=self.config.portfolio_average_delay, deadline=solve_deadline,
            fixed_policies=fixed, required_actions=required, policy_prior=prior,
            warm_start_weight=self.config.warm_start_weight, threads=self.config.threads)
        self.early_solver, self.early_identity = solver, identity
        # Leave time for an exact best-response check in the learned game.
        certificate_reserve = min(2., self.config.max_decision_seconds * .1)
        stats = solver.advance(self.config.portfolio_iterations, deadline=solve_deadline-certificate_reserve)
        self._stats['early_completed_sweeps'] += stats['iterations']
        self._stats['early_stop_' + stats['stopped_reason']] += 1
        if stats['iterations'] < self.config.portfolio_min_iterations:
            self._stats['early_rejected_immature'] += 1
            return None
        certificate = solver.certificate(deadline=solve_deadline)
        if (certificate is None or not math.isfinite(certificate['search_nash_conv_bb'])
                or certificate['search_nash_conv_bb'] > certificate['blueprint_nash_conv_bb'] + 1e-8):
            self._stats['early_rejected_model_game_certificate'] += 1
            return None
        self._stats['early_model_game_certificate_count'] += 1
        self._stats['early_model_game_nash_conv_bb_sum'] += certificate['search_nash_conv_bb']
        # Reject branches to which the new opponent profile assigns no mass.
        traced, posterior = root.clone(), reach.copy()
        for code in view.public_history[len(root._public_history):]:
            context = public_context(traced.decision_view())
            actions, probabilities = solver.policy_at(context)
            native = native_from_code(code)
            posterior[traced.current_player()] *= probabilities[:, actions.index(native)]
            traced.apply_native_action(native)
        other = posterior[1]
        by_card = np.bincount(HAND_ARRAY.ravel(), weights=np.repeat(other, 2), minlength=52)
        joint = posterior[0] @ np.maximum(0, other.sum() - by_card[HAND_ARRAY[:, 0]]
                                          - by_card[HAND_ARRAY[:, 1]] + other)
        if not math.isfinite(joint) or joint <= 0:
            self._stats['early_rejected_zero_reach'] += 1
            return None
        actions, learned = solver.policy_at(public_context(view))
        valid = np.flatnonzero(~np.isin(HAND_ARRAY, view.board_cards).any(axis=1))
        priors = self.oracle.many([replace(view, hole_cards=HANDS[i]) for i in valid])
        weight = (self.config.portfolio_max_mixture * stats['iterations'] /
                  (stats['iterations'] + self.config.portfolio_prior_iterations))
        rows = {}
        for i, menu in zip(valid, priors):
            prior = native_probabilities(view, menu)
            row = {a: (1-weight)*p for a, p in prior.items()}
            for j, a in enumerate(actions):
                row[a] = row.get(a, 0.) + weight * float(learned[i, j])
            rows[int(i)] = normalise(row)
        self._stats['early_all_hand_sweeps'] += len(valid) * stats['iterations']
        return rows

    def native_action_probabilities_from_view(self, view, *, decision_deadline=None):
        probabilities = super().native_action_probabilities_from_view(
            view, decision_deadline=decision_deadline)
        if view.street < 2:
            self._stats['early_searched_decisions' if self.last_rows is not None
                        else 'early_fallback_decisions'] += 1
        return probabilities
