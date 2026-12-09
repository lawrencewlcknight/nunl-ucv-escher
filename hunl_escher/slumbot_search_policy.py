"""Live Slumbot opponent likelihoods around the existing advanced search.

Slumbot may raise to amounts absent from P368's discrete action menu. Only the
opponent's private-hand likelihood for that observation is approximated here:
interpolate neighboring legal blueprint raise likelihoods in log-pot units, or
use the nearest raise at an endpoint. Exact chip amounts and public history are
always replayed unchanged. This is an opponent model, not a search safety claim.
The frozen blueprint and the advanced solver/configuration are unchanged.
"""
from collections import Counter
import math

from .advanced_search import AdvancedSearchPolicy, CommittedBeliefs
from .modicum import public_context


OPPONENT_ACTION_MODEL = "log1p_raise_increment_over_public_pot_v1"


class SlumbotCommittedBeliefs(CommittedBeliefs):
    """Exact own-action snapshots with an explicit off-menu opponent model."""

    def __init__(self, game, oracle, floor):
        super().__init__(game, oracle, floor)
        self._translation_stats = Counter()
        self._translated_events = set()

    def diagnostics(self):
        return dict(self._translation_stats)

    def likelihood(self, view, native):
        if type(native) is not int:
            raise ValueError("Observed native action must be an integer")
        if native in view.native_actions:
            return super().likelihood(view, native)
        context = public_context(view)
        if context in self.own_contexts:
            raise ValueError("Own off-menu action cannot use the opponent model")
        if native < 2:
            raise ValueError("Only off-menu opponent raises may be translated")
        raises = sorted({amount for amount, legal in zip(view.native_actions, view.legal_mask)
                         if legal and amount is not None and amount >= 2})
        if not raises:
            raise ValueError("Off-menu opponent raise has no legal raise model")
        if (view.min_raise_to is None or view.max_raise_to is None
                or not view.min_raise_to <= native <= view.max_raise_to):
            raise ValueError("Off-menu opponent raise is outside legal bounds")
        if view.pot <= 0:
            raise ValueError("Opponent raise model requires a positive public pot")
        key = context, native
        if key in self.likelihood_cache:
            return self.likelihood_cache[key]

        if native < raises[0] or native > raises[-1]:
            nearest = raises[0] if native < raises[0] else raises[-1]
            values = super().likelihood(view, nearest)
            kind = "opponent_off_menu_clamps"
        else:
            lower = max(amount for amount in raises if amount < native)
            upper = min(amount for amount in raises if amount > native)
            # Native actions are total contributions over the entire hand.
            # Subtract the current largest contribution to obtain the raise
            # increment above the price of calling; the public pot is pre-action.
            price = max(view.contributions)
            coordinate = lambda amount: math.log1p((amount - price) / view.pot)
            low, high, actual = map(coordinate, (lower, upper, native))
            weight = min(1., max(0., (actual - low) / (high - low)))
            values = ((1. - weight) * super().likelihood(view, lower)
                      + weight * super().likelihood(view, upper))
            values.flags.writeable = False
            kind = "opponent_off_menu_interpolations"
        # The parent supplies board blockers, frozen/committed rows and the
        # explicit opponent likelihood floor before this convex interpolation.
        self.likelihood_cache[key] = values
        if key not in self._translated_events:
            self._translated_events.add(key)
            self.off_menu_actions += 1
            self._translation_stats["opponent_off_menu_likelihood_events"] += 1
            self._translation_stats[kind] += 1
        return values


class SlumbotSearchPolicy(AdvancedSearchPolicy):
    """Advanced search with Slumbot likelihoods; reset explicitly every hand.

    The base class's observation heuristic cannot distinguish two consecutive
    hands with identical cards and history. The live runner must call reset_hand
    at each new-hand boundary, even if the new hand terminates without a decision.
    Diagnostics retain translation totals across those resets.
    """

    def __init__(self, *args, **kwargs):
        # Set by the live agent from the start of the complete choose call.
        # A detected/explicit hand reset must not erase an in-flight deadline.
        self.decision_deadline = None
        super().__init__(*args, **kwargs)

    def action_probabilities_from_view(self, view, *, decision_deadline=None):
        if decision_deadline is not None and not math.isfinite(decision_deadline):
            raise ValueError('decision_deadline must be finite')
        deadline = self.decision_deadline
        if decision_deadline is not None:
            deadline = decision_deadline if deadline is None else min(deadline, decision_deadline)
        return super().action_probabilities_from_view(view, decision_deadline=deadline)

    def reset_hand(self):
        previous = getattr(self, "beliefs", None)
        if isinstance(previous, SlumbotCommittedBeliefs):
            self._stats.update(previous.diagnostics())
        super().reset_hand()
        self.beliefs = SlumbotCommittedBeliefs(self.game, self.oracle, self.config.range_floor)

    def diagnostics(self):
        result = Counter(super().diagnostics())
        result.update(self.beliefs.diagnostics())
        return dict(result)
