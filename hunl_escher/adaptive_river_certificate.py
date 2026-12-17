"""Read-only certificate for the actual full-menu river root commitment.

The learned search tree omits some blueprint actions.  Its played root is a
mixture with the full blueprint, so projecting that mixture back onto the
search menu would certify a different strategy.  This evaluation-only tree
includes every legal root action.  Descendants retain the search abstraction;
previously unrepresented branches use frozen blueprint continuation policies.
It is not a certificate of the full game or of future re-solving decisions.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .modicum import HANDS, public_context, rebuild_public
from .parallel_range_search import ParallelRangeSearch
from .range_search import RangeSearchLimit
from .search_cfr import SearchBudgetExpired


CERTIFICATE_SCOPE = (
    'exact full-range river evaluation with the published full-legal root mixture; '
    'unchanged restricted descendant betting trees, source average continuation '
    'policies on shared nodes and frozen blueprint continuations on added root branches; '
    'not full-game exploitability or a guarantee about later re-solving')


class _FullRootEvaluation(ParallelRangeSearch):
    def __init__(self, source, public, *, deadline, max_memory_bytes):
        self._source = source
        self._full_root_context = source.root_context
        super().__init__(
            source.game, public, source.reach, source.oracle,
            max_raises=source.max_raises, max_nodes=source.max_nodes,
            average_delay=source.average_delay, deadline=deadline,
            future_initialization='uniform', threads=source.threads, batch_size=1,
            max_memory_bytes=max_memory_bytes)

    def _legal_search_actions(self, view, raises):
        if public_context(view) == self._full_root_context:
            return tuple(a for a, legal in enumerate(view.legal_mask) if legal)
        return super()._legal_search_actions(view, raises)

    def _default(self, view, actions):
        node = self._source.nodes.get(public_context(view))
        if node is not None and tuple(actions) == tuple(node.actions):
            # Copy only immutable priors. Live averages are read at evaluation
            # time, after each completed source update, without sharing arrays.
            # _build also allocates regret/strategy-sum tables for each node;
            # bypassing the neural default must not bypass their admission.
            required = 3 * len(HANDS) * len(actions) * 8
            self._admit(required + 8 * 1024**2)
            self._table_bytes += required
            self._check()
            return node.default.copy()
        return super()._default(view, actions)


class PublishedRiverCertificate:
    """Cache one expanded evaluation tree for one live river solver.

    ``max_memory_bytes`` limits this shadow tree, *in addition* to the source.
    When omitted, the source's measured peak is deducted from its configured
    cap. Construction may raise ``SearchBudgetExpired``; evaluation returns
    ``None`` when its own deadline expires. Neither operation learns or changes
    the source's regrets, average strategies, RNG or learned tree.
    """
    def __init__(self, source, deadline=None, max_memory_bytes=None):
        started = time.monotonic()
        self.source = source
        self.shadow = None
        self.closed = False
        if source.street != 3 or source._closed:
            raise ValueError('A live river source solver is required')
        self._validate_deadline(deadline)
        if max_memory_bytes is None:
            maximum = source.diagnostics()['peak_accounted_memory_bytes']
            max_memory_bytes = source.max_memory_bytes - maximum
        if type(max_memory_bytes) is not int or max_memory_bytes < 1:
            raise RangeSearchLimit('No remaining max_memory_bytes for root certificate')
        dummy = tuple(card for card in range(52) if card not in source.board)[:4]
        public = rebuild_public(source.game, source.root.history, source.board,
                                (dummy[:2], dummy[2:]))
        old_oracle_deadline = source.oracle.deadline
        try:
            source.oracle.deadline = self._earlier(old_oracle_deadline, deadline)
            self.shadow = _FullRootEvaluation(source, public, deadline=deadline,
                                             max_memory_bytes=max_memory_bytes)
        finally:
            source.oracle.deadline = old_oracle_deadline
        self.extra_root_actions = tuple(a for a in self.shadow.actions
                                        if a not in source.actions)
        self.construction_seconds = time.monotonic() - started

    @staticmethod
    def _validate_deadline(deadline):
        if deadline is not None and not math.isfinite(deadline):
            raise ValueError('Certificate deadline must be finite')

    @staticmethod
    def _earlier(first, second):
        return second if first is None else first if second is None else min(first, second)

    def _profile(self, source, published_rows):
        shadow = self.shadow
        valid = shadow.kernels[shadow.board].valid
        indices = np.flatnonzero(valid)
        if set(published_rows) != set(map(int, indices)):
            raise ValueError('Published rows must cover every board-compatible holding exactly')
        actions = shadow.actions
        root_rows = np.zeros((len(HANDS), len(actions)), dtype=np.float64)
        for index in indices:
            shadow._check()
            row = published_rows[int(index)]
            if set(row) != set(actions):
                raise ValueError('Published root rows must retain all legal actions without projection')
            values = np.asarray([row[a] for a in actions], dtype=np.float64)
            if (not np.isfinite(values).all() or (values < 0).any()
                    or not np.isclose(values.sum(), 1., atol=1e-10, rtol=0.)):
                raise ValueError('Published root row is not a normalized probability distribution')
            root_rows[index] = values
        profile = {}
        for key, node in shadow.nodes.items():
            shadow._check()
            learned = source.nodes.get(key)
            if key == shadow.root_context:
                profile[key] = root_rows
            elif learned is not None:
                if tuple(node.actions) != tuple(learned.actions):
                    raise ValueError('Shared descendant action menus differ')
                profile[key] = source._average(learned).copy()
            else:
                profile[key] = node.default.copy()
        return profile, root_rows

    def evaluate(self, source, published_rows, deadline=None):
        if self.closed or self.shadow is None:
            raise RuntimeError('Certificate is closed')
        if source is not self.source or source._closed:
            raise ValueError('Certificate belongs to a different or closed source solver')
        self._validate_deadline(deadline)
        started = time.monotonic()
        shadow = self.shadow
        old_deadline = shadow.deadline
        shadow.deadline = deadline
        try:
            shadow._check()
            profile, root_rows = self._profile(source, published_rows)
            packed = shadow._pack(None)
            shadow._admit(shadow._working_bytes(packed))
            values, _ = shadow._compiled_walk(packed, 0, profile)
            expected = float(shadow.reach[0] @ values / shadow.joint_mass)
            best = []
            for player in (0, 1):
                values, _ = shadow._compiled_walk(packed, player, profile, best_response=True)
                best.append(float(shadow.reach[player] @ values / shadow.joint_mass))
            if not math.isfinite(expected) or not np.isfinite(best).all() or sum(best) < -1e-8:
                raise FloatingPointError('Invalid published-profile river certificate')
            actor = shadow.root.player
            compatible = shadow.kernels[shadow.board].compatible_mass(shadow.reach[1-actor])
            marginal = shadow.reach[actor] * compatible / shadow.joint_mass
            extra_columns = [shadow.actions.index(a) for a in self.extra_root_actions]
            extra_mass = (root_rows[:, extra_columns].sum(axis=1)
                          if extra_columns else np.zeros(len(HANDS)))
            shadow._check()
            return {
                'status': 'complete', 'scope': CERTIFICATE_SCOPE,
                'deployed_nash_conv_bb': max(0., sum(best)),
                'deployed_expected_p0_bb': expected,
                'deployed_best_response_values_bb': best,
                'source_iterations': source.iterations,
                'iterations': source.iterations,
                'root_private_hands': int(shadow.kernels[shadow.board].valid.sum()),
                'root_actions': list(shadow.actions),
                'added_root_actions': list(self.extra_root_actions),
                'added_root_action_probability': float(marginal @ extra_mass),
                'added_root_action_probability_max': float(extra_mass.max()),
                'shadow_decision_nodes': len(shadow.nodes),
                'shadow_peak_accounted_memory_bytes': shadow.diagnostics()['peak_accounted_memory_bytes'],
                'construction_seconds': self.construction_seconds,
                'elapsed_seconds': time.monotonic() - started,
            }
        except SearchBudgetExpired:
            return None
        finally:
            shadow.deadline = old_deadline

    def close(self):
        if self.closed:
            return
        if self.shadow is not None:
            self.shadow.close()
        self.closed = True
