"""Search-conditioned opponent likelihoods and discounted full turn sweeps."""
from __future__ import annotations

import ctypes
import time

import numpy as np

from .combined_range_search import CombinedRangeSearch
from .combined_search import CombinedSearchPolicy
from .modicum import HANDS, public_context
from .rebel_belief import PBS
from .slumbot_search_policy import SlumbotCommittedBeliefs
from .sweep_weight_evaluate import full_root_rows


class DiscountedTurn(CombinedRangeSearch):
    """Opt in once per turn solve, before the first table is registered."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        enable = self.native_library.hunl_combined_set_dcfr
        enable.argtypes = [ctypes.c_void_p]
        enable.restype = ctypes.c_int
        if enable(self._handle):
            self.close()
            raise ValueError("DCFR requires full turn sweeps")

    def diagnostics(self):
        return dict(super().diagnostics(), solver="full48_dcfr_1.5_0_2")


def blueprint_matrix(view, oracle):
    actions, rows = full_root_rows(view, oracle)
    result = np.zeros((len(HANDS), len(view.legal_mask)))
    result[:, actions] = rows
    return result


class LearnedBeliefs(SlumbotCommittedBeliefs):
    """The predictor sees the public prefix strictly BEFORE the observed action."""

    def __init__(self, game, oracle, floor, predictor):
        super().__init__(game, oracle, floor)
        self.predictor = predictor
        self.updates = []

    def likelihood(self, view, native):
        context = public_context(view)
        if (view.street < 2 or context in self.own_contexts or native not in view.native_actions):
            return super().likelihood(view, native)
        key = context, native
        if key not in self.likelihood_cache:
            # at(prefix) replays only earlier actions, whose likelihoods are
            # already frozen. Never condition this prediction on future cards.
            state, reach = self.at(view)
            pbs = PBS.from_state(state, reach)
            prior = blueprint_matrix(view, self.oracle)
            rows, weight = self.predictor.predict(pbs, prior)
            self.oracle.check_budget()
            index = view.native_actions.index(native)
            values = ((1 - self.floor) * rows[:, index] + self.floor / sum(view.legal_mask))
            values[~pbs.valid] = 0.
            values.flags.writeable = False
            self.likelihood_cache[key] = values
            self.updates.append((context, index, weight, sum(view.legal_mask), prior[:, index].copy(),
                                 reach[view.actor].copy(), values))
            self._translation_stats["learned_updates" if weight else "unsupported_updates"] += 1
        return self.likelihood_cache[key]


class RangeDCFRPolicy(CombinedSearchPolicy):
    def __init__(self, game, blueprint, config, predictor):
        self.predictor = predictor
        super().__init__(game, blueprint, config)

    def reset_hand(self):
        super().reset_hand()
        self.beliefs = LearnedBeliefs(self.game, self.oracle, self.config.range_floor,
                                      self.predictor)

    def _make_range_search(self, street, *args, **kwargs):
        if street == 2:
            return DiscountedTurn(*args, **kwargs)
        return super()._make_range_search(street, *args, **kwargs)


def turn_certificate(solver, deadline):
    """Exact restricted-game NashConv in bb, using the average strategy.

    Before the chance node, choose a best action only AFTER integrating
    future boards. After chance both players can respond to the public river.
    Each legal pair of holdings leaves 44 equally probable river cards.
    """
    if solver.street != 2 or not solver.iterations or len(solver.board_counts) != 48:
        raise ValueError("Expected a completed full turn solve")

    def walk(node, seat, other):
        if time.monotonic() >= deadline:
            raise TimeoutError("Turn best response exceeded audit budget")
        if node.kind == "terminal":
            kernel = solver.kernels[node.board]
            if node.folder is None:
                return kernel.showdown(other, player=seat, spent=node.spent)
            payoff = -node.spent[seat] if node.folder == seat else node.spent[1-seat]
            return (payoff / 100) * kernel.compatible_mass(other)
        result = np.zeros(len(HANDS))
        if node.kind == "chance":
            if node.children.keys() != solver.board_counts.keys():
                raise ValueError("Incomplete chance expansion")
            for child in node.children.values():
                valid = solver.kernels[child.board].valid
                result += valid * walk(child, seat, other * valid)
            return result / 44.
        if node.player == seat:
            # One maximum per private holding, never per joint deal.
            return np.maximum.reduce([walk(node.children[a], seat, other) for a in node.actions])
        policy = solver._average(node)
        for j, action in enumerate(node.actions):
            result += walk(node.children[action], seat, other * policy[:, j])
        return result

    values = [float(solver.reach[i] @ walk(solver.root, i, solver.reach[1-i])
                    / solver.joint_mass) for i in (0, 1)]
    if not np.isfinite(values).all() or sum(values) < -1e-7:
        raise ArithmeticError("Invalid turn best responses")
    return dict(best_response_bb=values, nashconv_bb=max(0., sum(values)))
