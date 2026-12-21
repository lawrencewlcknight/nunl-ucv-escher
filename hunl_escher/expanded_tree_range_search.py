"""Complete P368 bet-size menus throughout the capped turn/river game.

Both players retain every distinct legal menu action until the existing
per-street aggressive-action cap, counted from the searched root and reset on
each future street. At the cap, only fold/check-call remain.
Thus this expands bet sizes, not the raising-depth approximation. Full public
river sweeps and the Combined native update/atomic-publication rules are kept.
"""
from __future__ import annotations

import numpy as np

from .combined_range_search import CombinedRangeSearch, warmup_compiled
from .modicum import HANDS, public_context
from .range_search import RESTRICTED_ACTIONS, RangeSearchLimit


EXPANDED_TREE_ENGINE_REVISION = 1


def intended_actions(view, raises, max_raises):
    """Canonical P368 menu subject only to the declared aggressive-action cap."""
    legal = tuple(a for a, allowed in enumerate(view.legal_mask) if allowed)
    native = tuple(view.native_actions[a] for a in legal)
    if not legal or None in native or len(set(native)) != len(native):
        raise RangeSearchLimit('Expanded-tree menu requires distinct legal native actions')
    actions = tuple(a for a in legal if raises < max_raises or view.native_actions[a] in (0, 1))
    if not actions:
        raise RangeSearchLimit('Expanded-tree cap left no legal fold/check-call action')
    return actions


class ExpandedTreeRangeSearch(CombinedRangeSearch):
    """The existing resident engine on an expanded, explicitly capped tree.

    Construction verifies each information set's complete intended actions and
    all-hand table dimensions. Deployment then certifies all public plans,
    information sets and completed update counters. Native staging has already
    checked every table cell for finiteness before its atomic bank publication;
    finalization does not rescan gigabytes of immutable learning payloads.
    """

    def __init__(self, game, public_state, reach, oracle, **kwargs):
        view = public_state.decision_view()
        self.expanded_root_context = public_context(view)
        self._expanded_chance_nodes = []
        self._expanded_certified_rounds = None
        self._expanded_certificate = None
        self._expanded_summary = None
        if view.street == 2 and kwargs.get('batch_size', 48) != 48:
            raise ValueError('Expanded-tree turn search requires complete 48-card sweeps')
        super().__init__(game, public_state, reach, oracle, **kwargs)

    def _legal_search_actions(self, view, raises):
        return intended_actions(view, raises, self.max_raises)

    def _build(self, state, raises, folder=None):
        view = None if state.is_terminal() or state.is_chance_node() else state.decision_view()
        expected = intended_actions(view, raises, self.max_raises) if view is not None else None
        node = super()._build(state, raises, folder)
        if node.kind == 'chance':
            self._expanded_chance_nodes.append(node)
        elif node.kind == 'decision':
            shape = (len(HANDS), len(expected))
            if (tuple(node.actions) != expected or set(node.children) != set(expected)
                    or node.fixed or any(table.shape != shape
                        for table in (node.default, node.regrets, node.strategy_sum))):
                raise RangeSearchLimit('Incomplete expanded-tree information-set construction')
            # The parent validates finite/nonnegative initialization before the
            # native table is registered. Store only small public metadata.
            node.expanded_actions = expected
            node.expanded_added_actions = tuple(a for a in expected
                if view.action_menu[a] not in RESTRICTED_ACTIONS)
            node.expanded_cap_boundary = (raises >= self.max_raises and any(
                legal and view.native_actions[a] >= 2 for a, legal in enumerate(view.legal_mask)))
            node.expanded_raises = raises
        self._expanded_summary = None
        return node

    def _coverage_summary(self):
        signature = (len(self.nodes), self.node_count, len(self._native_ids), len(self._native_plans))
        if self._expanded_summary is not None and self._expanded_summary[0] == signature:
            return self._expanded_summary[1]
        counts = {board: int(kernel.valid.sum()) for board, kernel in self.kernels.items()}
        rows = cells = added = added_future = capped = 0
        for node in self.nodes.values():
            count = counts[node.board]
            rows += count
            cells += count * len(node.actions)
            extra = len(getattr(node, 'expanded_added_actions', ()))
            added += extra
            if node.context != self.expanded_root_context:
                added_future += extra
            capped += int(getattr(node, 'expanded_cap_boundary', False))
        summary = dict(decision_nodes=len(self.nodes), hand_rows=rows, action_cells=cells,
            added_action_columns=added, added_future_action_columns=added_future,
            cap_boundary_nodes=capped)
        self._expanded_summary = signature, summary
        return summary

    def validate_tree_learning(self, blueprint, iterations):
        """Certify the entire intended tree before any root mixture can play."""
        valid = self.kernels[self.board].valid
        indices = set(map(int, np.flatnonzero(valid)))
        expected_actions = set(self.root.expanded_actions)
        if (self.root.context != self.expanded_root_context or tuple(self.actions) != self.root.expanded_actions
                or set(blueprint) != indices
                or any(set(row) != expected_actions for row in blueprint.values())):
            raise RangeSearchLimit('Incomplete expanded-tree root commitment coverage')
        if (iterations != self.iterations or iterations <= self.average_delay
                or set(self.nodes) != set(self._native_ids)
                or len(self._native_tables) != len(self.nodes)
                or len(set(self._native_ids.values())) != len(self.nodes)):
            raise RangeSearchLimit('Incomplete expanded-tree native information-set coverage')
        expected_plans = set(self.board_counts) if self.street == 2 else {52}
        if self._native_plans != expected_plans:
            raise RangeSearchLimit('Incomplete expanded-tree public-plan coverage')
        if self.street == 2:
            if len(expected_plans) != 48 or set(self.board_counts.values()) != {iterations}:
                raise RangeSearchLimit('Incomplete expanded-tree public-card update coverage')
            for chance in self._expanded_chance_nodes:
                if set(chance.children) != expected_plans:
                    raise RangeSearchLimit('Incomplete expanded-tree future river branches')
        for node in self.nodes.values():
            expected = getattr(node, 'expanded_actions', ())
            if (not expected or tuple(node.actions) != expected or set(node.children) != set(expected)
                    or node.fixed or node.sweeps != iterations
                    or node.average_sweeps != iterations-self.average_delay
                    or any(table.shape != (len(HANDS), len(expected))
                           for table in (node.default, node.regrets, node.strategy_sum))):
                raise RangeSearchLimit('Incomplete expanded-tree action/holding update coverage')
        # Future nodes with zero own reach may legitimately have zero average
        # mass and use their initialized strategy. Counterfactual updates still
        # cover those rows. At the root, every compatible holding is averaged.
        sums = self.root.strategy_sum[valid]
        learned = self.root_policy()[valid]
        if (not np.isfinite(sums).all() or (sums < 0).any() or (sums.sum(axis=1) <= 0).any()
                or not np.isfinite(learned).all() or (learned < 0).any()
                or not np.allclose(learned.sum(axis=1), 1., atol=1e-10, rtol=0)):
            raise RangeSearchLimit('Invalid expanded-tree root average strategy')
        self._expanded_certified_rounds = iterations
        self._expanded_certificate = dict(self._coverage_summary())
        return True

    def diagnostics(self):
        result = super().diagnostics()
        summary = self._coverage_summary()
        complete_plans = self._native_plans == (set(self.board_counts) if self.street == 2 else {52})
        valid = self._expanded_certified_rounds == self.iterations and self._expanded_certified_rounds is not None
        result.update({
            'expanded_tree_engine_revision': EXPANDED_TREE_ENGINE_REVISION,
            'expanded_tree_complete_action_coverage': bool(complete_plans and len(self._native_ids) == len(self.nodes)),
            'expanded_tree_learning_coverage_valid': valid,
            'expanded_tree_covered_decision_nodes': summary['decision_nodes'],
            'expanded_tree_covered_hand_rows': summary['hand_rows'],
            'expanded_tree_covered_action_cells': summary['action_cells'],
            'expanded_tree_added_action_columns': summary['added_action_columns'],
            'expanded_tree_added_future_action_columns': summary['added_future_action_columns'],
            'expanded_tree_cap_boundary_nodes': summary['cap_boundary_nodes'],
            'expanded_tree_completed_update_rounds': self.iterations,
            'expanded_tree_root_action_ids': list(self.actions),
            'expanded_tree_chance_nodes': len(self._expanded_chance_nodes),
            'expanded_tree_registered_public_plans': len(self._native_plans),
            'expanded_tree_declared_aggressive_action_cap': self.max_raises,
            'expanded_tree_scope': 'complete canonical P368 menus for both players until the per-street aggressive-action cap; fold/check-call at the cap',
            'expanded_tree_finite_update_proof': 'native staging checks every action/holding cell before atomic publication; metadata validates the entire intended tree',
        })
        return result


def verify_backend():
    """Bounded independent full-tree parity, hand coverage and atomic aborts."""
    from .game import load_hunl_game
    from .modicum import BlueprintOracle
    from .parallel_range_search import ParallelRangeSearch
    from .river_sweep_range_search import RiverSweepRangeSearch

    class Prior:
        def action_probabilities_from_view(self, view):
            actions = [a for a, legal in enumerate(view.legal_mask) if legal]
            weights = np.asarray([7. if a == 1 else 1. for a in actions])
            return dict(zip(actions, weights/weights.sum()))

    class ReferenceMenu:
        def _legal_search_actions(self, view, raises):
            return tuple(a for a, legal in enumerate(view.legal_mask)
                if legal and (raises < self.max_raises or view.native_actions[a] in (0, 1)))

    class TurnReference(ReferenceMenu, RiverSweepRangeSearch):
        pass

    class RiverReference(ReferenceMenu, ParallelRangeSearch):
        pass

    metadata, fixtures = warmup_compiled(), []
    for street in (3, 2):
        game, state = load_hunl_game(), None
        state = game.new_initial_state()
        for card in (48, 49, 0, 1):
            state.apply_native_action(card)
        board = iter((12, 17, 22, 27, 32))
        while state.is_chance_node() or state.decision_view().street < street:
            state.apply_native_action(next(board) if state.is_chance_node() else 1)
        reach = np.vstack((np.linspace(.2, 1.2, len(HANDS)), np.linspace(1.3, .3, len(HANDS))))
        cap = 1 if street == 2 else 2
        kwargs = dict(seed=73, max_raises=cap, average_delay=0, batch_size=48 if street == 2 else 1)
        candidate = ExpandedTreeRangeSearch(game, state, reach, BlueprintOracle(Prior(), 50000), threads=2, **kwargs)
        reference = (TurnReference if street == 2 else RiverReference)(
            game, state, reach, BlueprintOracle(Prior(), 50000), threads=1, **kwargs)
        try:
            candidate.advance(3)
            reference.advance(3)
            if candidate.nodes.keys() != reference.nodes.keys():
                raise AssertionError('Expanded native/reference trees differ')
            maximum = 0.
            for context, node in candidate.nodes.items():
                other = reference.nodes[context]
                for actual, expected in ((node.regrets, other.regrets), (node.strategy_sum, other.strategy_sum)):
                    maximum = max(maximum, float(np.max(np.abs(actual-expected))))
                    np.testing.assert_allclose(actual, expected, atol=3e-9, rtol=2e-11)
            np.testing.assert_allclose(candidate.root_policy(), reference.root_policy(), atol=2e-11, rtol=2e-11)
            view = state.decision_view()
            rows = {int(i): Prior().action_probabilities_from_view(view)
                    for i in np.flatnonzero(candidate.kernels[candidate.board].valid)}
            candidate.validate_tree_learning(rows, 3)
            saved = {key: (node.regrets.copy(), node.strategy_sum.copy()) for key, node in candidate.nodes.items()}
            candidate._abort_after_card = 48
            result = candidate.advance(1)
            if result['stopped_reason'] != 'deadline' or candidate.iterations != 3:
                raise AssertionError('Incomplete expanded-tree learning was published')
            for key, (regrets, sums) in saved.items():
                np.testing.assert_array_equal(candidate.nodes[key].regrets, regrets)
                np.testing.assert_array_equal(candidate.nodes[key].strategy_sum, sums)
            candidate.validate_tree_learning(rows, 3)
            coverage = candidate._coverage_summary()
            fixtures.append(dict(street=street, completed_rounds=3, max_learning_error=maximum,
                atomic_cancellation_verified=True, intended_tree_coverage_verified=True,
                declared_aggressive_action_cap=cap, **coverage))
        finally:
            candidate.close()
            reference.close()
    return dict(status='VERIFIED', expanded_tree_engine_revision=EXPANDED_TREE_ENGINE_REVISION,
        compiled=metadata, fixtures=fixtures,
        scope='Fixed-work expanded-tree parity and cancellation; bounded cap-one turn and cap-two river fixtures, not a playing-strength result')
