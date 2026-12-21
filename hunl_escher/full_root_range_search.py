"""Combined search with the complete canonical P368 menu at the live root.

Only that public information set is enlarged. Descendants retain the existing
restricted menu, raise cap and uniform future-river initialization. The native
engine already supports variable action counts, including full-hand updates of
the added root columns, so no alternative traversal or learning rule is needed.
"""
from __future__ import annotations

import numpy as np

from .combined_range_search import CombinedRangeSearch, warmup_compiled
from .modicum import HANDS, public_context
from .range_search import RESTRICTED_ACTIONS, RangeSearchLimit


FULL_ROOT_ENGINE_REVISION = 1


def canonical_root_actions(view):
    """Use the adapter's already-deduplicated legal menu, without new bet sizes."""
    actions = tuple(a for a, legal in enumerate(view.legal_mask) if legal)
    native = tuple(view.native_actions[a] for a in actions)
    if not actions or None in native or len(set(native)) != len(native):
        raise RangeSearchLimit('Full-root menu must contain distinct legal native actions')
    return actions


class FullRootRangeSearch(CombinedRangeSearch):
    """Full legal root, restricted descendants, atomic resident learning banks."""

    def __init__(self, game, public_state, reach, oracle, **kwargs):
        view = public_state.decision_view()
        self.full_root_context = public_context(view)
        self.full_root_actions = canonical_root_actions(view)
        self.full_root_added_actions = tuple(a for a in self.full_root_actions
                                             if view.action_menu[a] not in RESTRICTED_ACTIONS)
        self._root_validation_completed = False
        if view.street == 2 and kwargs.get('batch_size', 48) != 48:
            raise ValueError('Full-root turn search requires complete 48-card sweeps')
        super().__init__(game, public_state, reach, oracle, **kwargs)
        try:
            self.validate_root_structure()
        except BaseException:
            self.close()
            raise

    def _legal_search_actions(self, view, raises):
        if public_context(view) == self.full_root_context:
            actions = canonical_root_actions(view)
            if actions != self.full_root_actions:
                raise RangeSearchLimit('Root action menu changed during public reconstruction')
            return actions
        return super()._legal_search_actions(view, raises)

    def validate_root_structure(self):
        """Reject incomplete construction; never silently trim an expensive bet."""
        root = self.root
        expected = (len(HANDS), len(self.full_root_actions))
        valid = self.kernels[self.board].valid
        if (root.kind != 'decision' or root.context != self.full_root_context
                or tuple(self.actions) != self.full_root_actions
                or tuple(root.actions) != self.full_root_actions
                or set(root.children) != set(self.full_root_actions)
                or root.fixed):
            raise RangeSearchLimit('Incomplete full-root action coverage')
        for table in (root.default, root.regrets, root.strategy_sum):
            if table.shape != expected or not np.isfinite(table[valid]).all():
                raise RangeSearchLimit('Incomplete full-root private-hand table coverage')
        prior = root.default[valid]
        if (prior < 0).any() or not np.allclose(prior.sum(axis=1), 1., atol=1e-10, rtol=0):
            raise RangeSearchLimit('Invalid complete-root blueprint initialization')
        return True

    def validate_root_learning(self, blueprint, iterations):
        """Certify all held-card/action rows before any mixed policy is deployed.

        A native commit publishes both seats and every root column together.
        The root counters therefore certify complete counterfactual updates,
        including zero-own-reach holdings, rather than sampled visit counts.
        """
        self.validate_root_structure()
        valid = self.kernels[self.board].valid
        indices = set(map(int, np.flatnonzero(valid)))
        actions = set(self.full_root_actions)
        if set(blueprint) != indices or any(set(row) != actions for row in blueprint.values()):
            raise RangeSearchLimit('Incomplete full-root blueprint commitment coverage')
        if (iterations != self.iterations or iterations <= self.average_delay
                or self.root.sweeps != iterations
                or self.root.average_sweeps != iterations - self.average_delay
                or self.full_root_context not in self._native_ids):
            raise RangeSearchLimit('Incomplete full-root learned update coverage')
        if self.street == 2 and (len(self._native_plans) != 48
                or set(self.board_counts.values()) != {iterations}):
            raise RangeSearchLimit('Incomplete full-root public-card update coverage')
        sums = self.root.strategy_sum[valid]
        if (sums < 0).any() or (sums.sum(axis=1) <= 0).any():
            raise RangeSearchLimit('Incomplete full-root average-strategy coverage')
        learned = self.root_policy()[valid]
        if (not np.isfinite(learned).all() or (learned < 0).any()
                or not np.allclose(learned.sum(axis=1), 1., atol=1e-10, rtol=0)):
            raise RangeSearchLimit('Invalid full-root learned strategy')
        self._root_validation_completed = True
        return True

    def diagnostics(self):
        result = super().diagnostics()
        valid = int(self.kernels[self.board].valid.sum())
        covered = (tuple(self.root.actions) == self.full_root_actions
                   and set(self.root.children) == set(self.full_root_actions))
        result.update({
            'full_root_engine_revision': FULL_ROOT_ENGINE_REVISION,
            'full_root_action_count': len(self.full_root_actions),
            'full_root_action_ids': list(self.full_root_actions),
            'full_root_added_action_count': len(self.full_root_added_actions),
            'full_root_added_action_ids': list(self.full_root_added_actions),
            'full_root_compatible_hands': valid,
            'full_root_complete_action_coverage': covered,
            'full_root_completed_update_rounds': self.root.sweeps,
            'full_root_learned_action_cells': valid * len(self.full_root_actions)
                if self.root.average_sweeps > 0 and covered else 0,
            'full_root_learning_coverage_valid': self._root_validation_completed,
            'full_root_scope': 'complete canonical P368 live root; unchanged restricted descendants',
        })
        return result


def verify_backend():
    """Bounded full-menu parity and atomic-cancellation engineering checks."""
    from .game import load_hunl_game
    from .modicum import BlueprintOracle
    from .parallel_range_search import ParallelRangeSearch
    from .river_sweep_range_search import RiverSweepRangeSearch

    class Prior:
        def action_probabilities_from_view(self, view):
            actions = canonical_root_actions(view)
            mass = np.asarray([a + 1. for a in actions])
            return dict(zip(actions, mass / mass.sum()))

    class ReferenceMenu:
        def __init__(self, game, state, *args, **kwargs):
            self.reference_root = public_context(state.decision_view())
            super().__init__(game, state, *args, **kwargs)

        def _legal_search_actions(self, view, raises):
            if public_context(view) == self.reference_root:
                return tuple(a for a, legal in enumerate(view.legal_mask) if legal)
            return super()._legal_search_actions(view, raises)

    class RiverReference(ReferenceMenu, ParallelRangeSearch):
        pass

    class TurnReference(ReferenceMenu, RiverSweepRangeSearch):
        pass

    metadata = warmup_compiled()
    fixtures = []
    for street in (3, 2):
        game = load_hunl_game()
        state = game.new_initial_state()
        for card in (48, 49, 0, 1):
            state.apply_native_action(card)
        board = iter((12, 17, 22, 27, 32))
        while state.is_chance_node() or state.decision_view().street < street:
            state.apply_native_action(next(board) if state.is_chance_node() else 1)
        reach = np.vstack((np.linspace(.2, 1.2, len(HANDS)), np.linspace(1.3, .3, len(HANDS))))
        options = dict(seed=71, max_raises=0, average_delay=0, batch_size=48 if street == 2 else 1)
        candidate = FullRootRangeSearch(game, state, reach, BlueprintOracle(Prior(), 50000), threads=2, **options)
        reference = (TurnReference if street == 2 else RiverReference)(
            game, state, reach, BlueprintOracle(Prior(), 50000), threads=1, **options)
        try:
            for count in (1, 2):
                candidate.advance(count)
                reference.advance(count)
            if candidate.nodes.keys() != reference.nodes.keys():
                raise AssertionError('Full-root native and reference trees differ')
            maximum = 0.
            for context, node in candidate.nodes.items():
                other = reference.nodes[context]
                for actual, expected in ((node.regrets, other.regrets),
                                         (node.strategy_sum, other.strategy_sum)):
                    maximum = max(maximum, float(np.max(np.abs(actual - expected))))
                    np.testing.assert_allclose(actual, expected, atol=3e-9, rtol=2e-11)
            np.testing.assert_allclose(candidate.root_policy(), reference.root_policy(), atol=2e-11, rtol=2e-11)
            view = state.decision_view()
            rows = {int(i): Prior().action_probabilities_from_view(view)
                    for i in np.flatnonzero(candidate.kernels[candidate.board].valid)}
            candidate.validate_root_learning(rows, 3)
            saved = {key: (node.regrets.copy(), node.strategy_sum.copy())
                     for key, node in candidate.nodes.items()}
            candidate._abort_after_seat = 1
            stopped = candidate.advance(1)
            if stopped['stopped_reason'] != 'deadline' or candidate.iterations != 3:
                raise AssertionError('Incomplete native root update was committed')
            for key, (regrets, sums) in saved.items():
                np.testing.assert_array_equal(candidate.nodes[key].regrets, regrets)
                np.testing.assert_array_equal(candidate.nodes[key].strategy_sum, sums)
            fixtures.append(dict(street=street, full_root_action_ids=list(candidate.actions),
                max_learning_error=maximum, completed_rounds=3, atomic_cancellation_verified=True,
                all_hand_root_coverage_verified=True, descendants='restricted max_raises=0 fixture'))
        finally:
            candidate.close()
            reference.close()
    return dict(status='VERIFIED', full_root_engine_revision=FULL_ROOT_ENGINE_REVISION,
                compiled=metadata, fixtures=fixtures,
                scope='Fixed-work full-root parity and atomic cancellation; not playing strength')
