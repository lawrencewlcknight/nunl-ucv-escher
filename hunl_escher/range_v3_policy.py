"""P368 General v2 with calibrated late large-bet updates and exact jam responses."""
from __future__ import annotations

import numpy as np

from .modicum import HAND_INDEX, public_context
from .range_dcfr_search import blueprint_matrix
from .range_search import HandKernel
from .range_v2_model import V2Beliefs, size_emission
from .range_v2_slumbot_policy import OfflineRangeV2Policy
from .range_v3_model import assess, inputs, large
from .rebel_belief import PBS


class V3Beliefs(V2Beliefs):
    def __init__(self, game, oracle, floor, predictor, ensemble):
        super().__init__(game, oracle, floor, predictor)
        self.ensemble = ensemble
        self.events = []

    def likelihood(self, view, native):
        ctx = public_context(view)
        key = ctx, native
        if ctx in self.own_contexts or key in self.likelihood_cache or not large(view, native):
            return super().likelihood(view, native)
        # Evaluate before the v2 style posterior observes this action. Let v2
        # update its style tracker exactly once, including on rejected updates.
        pbs = PBS.from_state(*self.reference.at(view))
        prior = blueprint_matrix(view, self.oracle)
        base = self.predictor.forecast(pbs, prior, self.styles)[0]
        x, b, mass = inputs(pbs, base)
        pred = self.ensemble.predict(x, b)
        _, learned, stats = assess(pred, b, mass, size_emission(pbs, native))
        weight = self.ensemble.weight * stats["trust"]
        original = super().likelihood(view, native)
        self.events.append(dict(street=view.street, native=int(native), weight=weight, **stats))
        self._translation_stats["v3_supported" if weight else "v3_unsupported"] += 1
        if weight:
            values = (1-weight)*original + weight*learned
            values[~pbs.valid] = 0.
            values.flags.writeable = False
            self.likelihood_cache[key] = values
        return self.likelihood_cache[key]


def equity(board, opponent, check_budget=lambda: None):
    """All holdings. Every compatible pair gives exactly 44 turn runouts.

    With unit stakes the showdown kernel returns wins minus losses. Sum
    unnormalised joint masses before division to respect river blockers.
    """
    root = HandKernel(board)
    mass = root.compatible_mass(opponent)
    value = np.zeros_like(mass)
    if len(board) == 5:
        value = root.showdown(opponent, player=0, spent=(100, 100))
    else:
        for card in range(52):
            if card not in board:
                check_budget()
                kernel = HandKernel((*board, card))
                value += kernel.showdown(opponent, player=0, spent=(100, 100))
        mass *= 44
    valid = root.valid & (mass > 1e-12)
    result = np.full(len(value), np.nan)
    result[valid] = .5 + .5*value[valid]/mass[valid]
    if not np.isfinite(result[valid]).all() or ((result[valid] < -1e-6) | (result[valid] > 1+1e-6)).any():
        raise ArithmeticError("Invalid all-in equity")
    return result.clip(0, 1)


class RangeV3Policy(OfflineRangeV2Policy):
    def __init__(self, *args, ensemble, **kwargs):
        self.ensemble = ensemble
        super().__init__(*args, **kwargs)

    def reset_hand(self):
        super().reset_hand()
        self.beliefs = V3Beliefs(self.game, self.oracle, self.config.range_floor,
                                 self.predictor, self.ensemble)
        self.v3_record = {}

    def action_probabilities_from_view(self, view, *, decision_deadline=None):
        self.v3_record = {}
        before = len(self.beliefs.events)
        result = super().action_probabilities_from_view(view, decision_deadline=decision_deadline)
        self.v3_record["updates"] = self.beliefs.events[before:]
        return result

    def _late(self, view, public, reach, blueprint, deadline):
        if view.to_call and view.stacks[1-view.actor] == 0 and view.min_raise_to is None:
            event = self.beliefs.events[-1] if self.beliefs.events else {}
            if event.get("weight", 0.) > 0 and event["street"] == view.street:
                eq = equity(view.board_cards, reach[1-view.actor], self.oracle.check_budget)
                odds = view.to_call / (view.pot+view.to_call)
                if np.isfinite(eq[list(blueprint)]).all():
                    rows = {h: {0: float(eq[h] < odds), 1: float(eq[h] >= odds)} for h in blueprint}
                    dealt = HAND_INDEX[tuple(sorted(view.hole_cards))]
                    self.v3_record.update(jam="exact", equity=float(eq[dealt]),
                        call_threshold=odds, call_cost_bb=view.to_call/100,
                        call_ev_over_fold_bb=float((eq[dealt]-odds)*(view.pot+view.to_call)/100))
                    if view.street == 2:
                        self.last_turn_mixture = 1.
                    self._stats["v3_exact_jams"] += 1
                    self._stats["late_mixture_sum"] += 1
                    self.last_solve_diagnostics = dict(solver="exact_all_in")
                    return rows, True
            self._stats["v3_jam_fallbacks"] += 1
            self.v3_record["jam"] = "general_v2"
        return super()._late(view, public, reach, blueprint, deadline)
