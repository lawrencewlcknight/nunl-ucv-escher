"""Coordinated, exact public-river enumeration over the compiled range game.

A turn update evaluates the 48 possible public cards against unchanged live
regrets, for both seats, and reduces their updates in ascending card order.
The mean retains the kernel's 48/44 importance factor: each compatible private
deal has 44 possible rivers. Folds before chance are averaged exactly once.
Only an atomic signed linear-CFR commit changes learning. A river root uses
the parent's alternating CFR+ traversal and commit without changes.
"""
from __future__ import annotations

import copy
import threading
import time

import numpy as np

from .modicum import HANDS
from .parallel_range_search import ParallelRangeSearch
from .parallel_range_search import verify_backend as _verify_parallel
from .parallel_range_search import warmup_compiled as _warmup_parallel
from .range_search import RangeSearchLimit
from .search_cfr import SearchBudgetExpired


class RiverSweepRangeSearch(ParallelRangeSearch):
    """One full 48-card turn sweep is one atomic linear-CFR update round.

    Card jobs share one persistent native pool with ``threads`` workers. The
    persistent Python executor only coordinates at most ``chunk_size`` jobs;
    it never creates a native pool per card. The numeric memory bound includes
    all reduced updates and the current chunk's scratch. Owned reduction arrays
    become commit staging in place, with conservative extra arithmetic reserves.
    The bound does not constrain the enclosing Python/Torch process's RSS.
    """

    def __init__(self, *args, threads=12, batch_size=48, chunk_size=None, **kwargs):
        if type(batch_size) is not int or batch_size != 48:
            raise ValueError("A full river sweep requires batch_size=48")
        if type(threads) is not int or not 1 <= threads <= 256:
            raise ValueError("threads must be an integer between 1 and 256")
        chunk_size = min(threads, 2) if chunk_size is None else chunk_size
        if type(chunk_size) is not int or not 1 <= chunk_size <= min(threads, 48):
            raise ValueError("chunk_size must be an integer between 1 and min(threads, 48)")
        self.chunk_size = chunk_size
        self._sweep_reserve_bytes = 0
        self._sweep_running = False
        self._work_lock = threading.Lock()
        self.sweep_attempts = 0
        self.card_work_started = 0
        self.card_work_finished = 0
        self.seat_work_finished = 0
        self.peak_chunk_cards = 0
        self.peak_chunk_working_bytes = 0
        self.peak_reduction_bytes = 0
        self.scheduler_seconds = 0.
        self.reduction_seconds = 0.
        self.staging_seconds = 0.
        self.sweep_seconds = 0.
        super().__init__(*args, threads=threads, batch_size=batch_size, **kwargs)

    def _admit(self, extra):
        return super()._admit(int(extra) + self._sweep_reserve_bytes)

    def _compiled_walk(self, *args, _prepared_sigma=None, _prepared_outputs=None, **kwargs):
        result = (super()._compiled_walk(*args, **kwargs) if _prepared_sigma is None else
                  self._compiled_prepared_walk(*args, sigma=_prepared_sigma,
                                               outputs=_prepared_outputs, **kwargs))
        if self._sweep_running:
            with self._work_lock:
                self.seat_work_finished += 1
        return result

    def _compiled_prepared_walk(self, packed, player, profile, *, sigma, outputs, workspace):
        """The parent's native traversal with already-frozen pair inputs.

        The two seats write disjoint decision slots, so one initialized pair of
        output buffers can hold both traversals. No live learning arrays alias
        these buffers. This avoids matching/copying the same policy twice and
        zeroing a second complete set of outputs for each public card.
        """
        self._check()
        own = self.kernels[self.board].valid.astype(np.float64)
        opponent = np.ascontiguousarray(self.reach[1-player], dtype=np.float64)
        delta, average = outputs
        values = np.empty(len(HANDS))
        seconds = max(0., self.deadline - time.monotonic()) if self.deadline is not None else 86400.
        arrays = [packed[name] for name in ("nodes", "children", "cards", "groups", "ranks", "valid",
                                           "order", "starts")]
        arrays.extend((sigma, own, opponent))
        result = self.library.hunl_parallel_walk(self._pool, *(a.ctypes.data for a in arrays),
            len(packed["nodes"]), len(HANDS), packed["depths"], player, 0,
            48/44, seconds, delta.ctypes.data, average.ctypes.data,
            workspace[0].ctypes.data, workspace[1].ctypes.data, values.ctypes.data)
        if result == 1:
            raise SearchBudgetExpired()
        if result:
            raise RuntimeError("Compiled full-sweep terminal traversal failed")
        if not all(np.isfinite(array).all() for array in (delta, average, values)):
            raise FloatingPointError("Nonfinite compiled full-sweep update")
        pending = {node.context: (delta[offset:offset + node.default.size].reshape(node.default.shape),
                                 average[offset:offset + node.default.size].reshape(node.default.shape))
                   for node, offset in packed["slots"] if node.player == player}
        return values, pending

    def _pair(self, packed):
        if not self._sweep_running:
            return super()._pair(packed)
        with self._work_lock:
            self.card_work_started += 1
        self._check()
        sigma = np.empty(packed["size"], dtype=np.float64)
        for node, offset in packed["slots"]:
            sigma[offset:offset + node.default.size] = self._matching(node).ravel()
        workspace = (np.empty((3, len(packed["nodes"]), len(HANDS))), np.empty(len(packed["nodes"])))
        outputs = (np.zeros_like(sigma), np.zeros_like(sigma))
        _, first = self._compiled_walk(packed, 0, {}, workspace=workspace,
                                      _prepared_sigma=sigma, _prepared_outputs=outputs)
        _, second = self._compiled_walk(packed, 1, {}, workspace=workspace,
                                       _prepared_sigma=sigma, _prepared_outputs=outputs)
        result = {**first, **second}
        with self._work_lock:
            self.card_work_finished += 1
        return result

    def _batch(self, count=None, *, cards=None):
        if self.street != 2:
            return super()._batch(count=count, cards=cards)
        canonical = tuple(sorted(self.board_counts))
        if (len(canonical) != 48 or (count is not None and count != 48)
                or (cards is not None and (len(cards) != 48 or set(cards) != set(canonical)))):
            raise ValueError("A turn sweep must enumerate all 48 distinct public river cards")
        # Normalize caller order so scheduling and reduction are reproducible,
        # including when the executor completes cards in a different order.
        cards = list(canonical)
        self.sweep_attempts += 1
        self._sweep_running = True
        started = time.monotonic()
        updates, reduced_bytes = {}, 0
        self._sweep_reserve_bytes = 0
        try:
            for offset in range(0, 48, self.chunk_size):
                prepare_started = time.monotonic()
                try:
                    packed = [self._pack(card) for card in cards[offset:offset + self.chunk_size]]
                    working = sum(self._working_bytes(item) for item in packed)
                    # Reserve reduction plus conservative extra arithmetic space
                    # throughout all construction, work and commit checks.
                    self._sweep_reserve_bytes = 3 * reduced_bytes + working
                    self._admit(0)
                    self.peak_chunk_cards = max(self.peak_chunk_cards, len(packed))
                    self.peak_chunk_working_bytes = max(self.peak_chunk_working_bytes, working)
                finally:
                    self.tree_preparation_seconds += time.monotonic() - prepare_started
                traversal_started = time.monotonic()
                futures = []
                try:
                    if self._executor is not None and len(packed) > 1:
                        schedule_started = time.monotonic()
                        futures = [self._executor.submit(self._pair, item) for item in packed]
                        self.scheduler_seconds += time.monotonic() - schedule_started
                    for index, item in enumerate(packed):
                        # Remove each consumed future, releasing its full-size
                        # native result arrays as soon as its rows are reduced.
                        future = futures[index] if futures else None
                        pending = future.result() if future is not None else self._pair(item)
                        if futures:
                            futures[index] = None
                        future = None
                        reduction_started = time.monotonic()
                        try:
                            for key, (delta, average) in pending.items():
                                self._check()
                                if not np.isfinite(delta).all() or not np.isfinite(average).all():
                                    raise FloatingPointError("Nonfinite full-sweep card update")
                                if key not in updates:
                                    required = delta.nbytes + average.nbytes
                                    self._admit(3 * required)
                                    updates[key] = (delta / 48., average / 48.)
                                    reduced_bytes += required
                                    self._sweep_reserve_bytes = 3 * reduced_bytes + working
                                else:
                                    updates[key][0][:] += delta / 48.
                                    updates[key][1][:] += average / 48.
                            self.peak_reduction_bytes = max(self.peak_reduction_bytes, reduced_bytes)
                            self._check()
                        finally:
                            self.reduction_seconds += time.monotonic() - reduction_started
                        del delta, average, pending
                    self._check()
                finally:
                    # Finish every submitted job before exposing an abort. No
                    # in-flight work may outlive the immutable round profile.
                    for future in futures:
                        if future is not None:
                            try:
                                future.result()
                            except BaseException:
                                pass
                    self.traversal_seconds += time.monotonic() - traversal_started
                    self._sweep_reserve_bytes = 3 * reduced_bytes
            self._check()
            return cards, updates
        finally:
            self._sweep_running = False
            self.sweep_seconds += time.monotonic() - started

    def advance(self, iterations, deadline=None):
        if type(iterations) is not int or iterations < 0:
            raise ValueError("iterations must be a nonnegative integer")
        if self.street != 2 or iterations == 0:
            return super().advance(iterations, deadline=deadline)
        if self._closed:
            raise RuntimeError("Solver is closed")
        if deadline is not None:
            self.deadline = deadline
        self.last_stop = "iteration_budget"
        for _ in range(iterations):
            rng = copy.deepcopy(self.rng.bit_generator.state)
            staging_started = None
            try:
                self._check()
                cards, updates = self._batch()
                t = self.iterations + 1
                weight = max(0, t - self.average_delay)
                staging_started = time.monotonic()
                # Each reduction array is separately allocated by division in
                # _batch. Consume these owned buffers as provisional next tables
                # instead of allocating another full tree of commit arrays.
                for key, (regrets, sums) in updates.items():
                    self._check()
                    node = self.nodes[key]
                    if (not regrets.flags.owndata or not sums.flags.owndata
                            or np.shares_memory(regrets, sums)
                            or any(np.shares_memory(array, live)
                                   for array in (regrets, sums)
                                   for live in (node.regrets, node.strategy_sum, node.default))):
                        raise RuntimeError("Full-sweep staging must own independent learning buffers")
                    regrets *= t
                    regrets += node.regrets
                    sums *= weight
                    sums += node.strategy_sum
                    if not np.isfinite(regrets).all() or not np.isfinite(sums).all():
                        raise FloatingPointError("Nonfinite staged full-sweep update")
                self._check()
            except (SearchBudgetExpired, RangeSearchLimit, FloatingPointError) as exc:
                self.rng.bit_generator.state = rng
                self.last_stop = ("deadline" if isinstance(exc, SearchBudgetExpired) else
                                  "structural_limit" if isinstance(exc, RangeSearchLimit) else "nonfinite_update")
                break
            finally:
                if staging_started is not None:
                    self.staging_seconds += time.monotonic() - staging_started
                self._sweep_reserve_bytes = 0
            # Every arithmetic operation and check precedes this pointer-only
            # commit; no partially staged round changes any learning table.
            for key, (regrets, sums) in updates.items():
                node = self.nodes[key]
                node.regrets, node.strategy_sum = regrets, sums
                node.sweeps += 1
                node.average_sweeps += int(weight > 0)
            self.iterations = t
            self.public_samples += len(cards)
            for card in cards:
                self.board_counts[card] += 1
                self.sample_draw_counts[card] += 1
        return self.diagnostics()

    def diagnostics(self):
        result = super().diagnostics()
        turn = self.street == 2
        committed = self.iterations if turn else 0
        result.update({
            "solver": "coordinated_full48river_linear_cfr" if turn else result["solver"],
            "compiled_backend": "cpp17_coordinated_full48river",
            "completed_full_sweeps": committed,
            "full_sweep_attempts": self.sweep_attempts,
            "completed_card_evaluations": 48 * committed,
            "completed_seat_evaluations": 96 * committed,
            "card_work_started": self.card_work_started,
            "card_work_finished": self.card_work_finished,
            "seat_work_finished": self.seat_work_finished,
            "aborted_full_sweeps": max(0, self.sweep_attempts - committed),
            "aborted_card_work": max(0, self.card_work_started - 48 * committed),
            "aborted_completed_card_work": max(0, self.card_work_finished - 48 * committed),
            "aborted_completed_seat_work": max(0, self.seat_work_finished - 96 * committed),
            "chunk_size": self.chunk_size if turn else 1,
            "peak_chunk_cards": self.peak_chunk_cards,
            "peak_chunk_working_bytes": self.peak_chunk_working_bytes,
            "peak_reduction_bytes": self.peak_reduction_bytes,
            "scheduler_seconds": self.scheduler_seconds,
            "reduction_seconds": self.reduction_seconds,
            "staging_seconds": self.staging_seconds,
            "staging_storage": "owned reduction arrays reused; atomic pointer commit",
            "full_sweep_seconds": self.sweep_seconds,
            "reduction_order": "ascending public card; both seats frozen; mean over 48",
        })
        if turn:
            result["coverage_unit"] = "completed full 48-card frozen-profile update rounds"
            result["turn_board_max_sweeps"] = max(self.board_counts.values())
        return result


def warmup_compiled():
    result = _warmup_parallel()
    result.update({"compiled_backend": "cpp17_coordinated_full48river",
                   "public_cards_per_turn_sweep": 48,
                   "parallelism": "bounded card chunks sharing one persistent native worker pool"})
    return result


def _verify_admission_reference(state, reach, oracle):
    """64 native commits against direct exact terminal payoff recurrence.

    This small response-to-all-in game isolates the complete update sequence.
    Its reference uses terminal contractions, not either solver's traversal or
    batch reduction, and the 256-round comparison is descriptive, not a claim
    about the appropriate budget or strength on production decision trees.
    """
    state = state.clone()
    state.apply_action(state.decision_view().action_menu.index("all_in"))
    solver = RiverSweepRangeSearch(state.get_game(), state, reach, oracle,
                                  max_raises=0, threads=1, average_delay=16)
    try:
        node = solver.root
        player = node.player
        if set(node.actions) != {0, 1}:
            raise AssertionError("Admission reference requires fold/call all-in response")
        payoffs = np.zeros_like(node.default)
        fold = node.children[0]
        payoffs[:, node.actions.index(0)] = (-fold.spent[player] / 100.
            * solver.kernels[solver.board].compatible_mass(solver.reach[1-player]))
        chance = node.children[1]
        if chance.kind != "chance":
            raise AssertionError("All-in call must proceed directly to river chance")
        for card in sorted(solver.board_counts):
            terminal = solver._chance_child(chance, card)
            if terminal.kind != "terminal" or terminal.folder is not None:
                raise AssertionError("All-in reference must have terminal showdown continuations")
            payoffs[:, node.actions.index(1)] += solver._kernel(terminal.board).showdown(
                solver.reach[1-player], player=player, spent=terminal.spent) / 44.
        regrets = np.zeros_like(node.default)
        sums = np.zeros_like(node.default)
        at_admission = None
        for t in range(1, 257):
            positive = np.maximum(regrets, 0.)
            mass = positive.sum(axis=1)
            sigma = np.divide(positive, mass[:, None], out=node.default.copy(), where=mass[:, None] > 0)
            value = (sigma * payoffs).sum(axis=1)
            regrets += t * (payoffs - value[:, None])
            sums += max(0, t - solver.average_delay) * sigma
            if t == 64:
                at_admission = (regrets.copy(), sums.copy())
        actual = solver.advance(64)
        if (actual["completed_full_sweeps"] != 64
                or set(solver.board_counts.values()) != {64}):
            raise AssertionError("Native backend failed complete 64-sweep admission reference")
        reference_regrets, reference_sums = at_admission
        errors = {
            "maximum_regret_error": float(np.max(np.abs(node.regrets - reference_regrets))),
            "maximum_average_error": float(np.max(np.abs(node.strategy_sum - reference_sums))),
        }
        np.testing.assert_allclose(node.regrets, reference_regrets, atol=1e-8, rtol=1e-11)
        np.testing.assert_allclose(node.strategy_sum, reference_sums, atol=1e-8, rtol=1e-11)
        reference_policy = np.divide(reference_sums, reference_sums.sum(axis=1)[:, None],
            out=node.default.copy(), where=reference_sums.sum(axis=1)[:, None] > 0)
        higher_policy = np.divide(sums, sums.sum(axis=1)[:, None],
            out=node.default.copy(), where=sums.sum(axis=1)[:, None] > 0)
        errors["maximum_policy_error"] = float(np.max(np.abs(solver.root_policy() - reference_policy)))
        np.testing.assert_allclose(solver.root_policy(), reference_policy, atol=1e-11, rtol=1e-11)
        return {"status": "VERIFIED", "admission_sweeps": 64, "comparison_sweeps": 256,
                "cards_per_sweep": 48, "seat_evaluations": 64 * 96, "average_delay": 16,
                "absolute_tolerance": 1e-8, "relative_tolerance": 1e-11,
                "policy_absolute_tolerance": 1e-11,
                "root_policy_l1_change": float(solver.reach[player] @ np.abs(higher_policy-reference_policy).sum(axis=1)),
                "qualification": "numerical_fixture_only_not_playing_strength",
                "reference": "direct blocker-aware exact fold/call values and signed linear-CFR recurrence",
                **errors}
    finally:
        solver.close()


def verify_backend():
    """Check the compiled game and an independent NumPy all-card reduction."""
    from .game import load_hunl_game
    from .modicum import BlueprintOracle, HANDS

    class Prior:
        def action_probabilities_from_view(self, view):
            legal = [i for i, flag in enumerate(view.legal_mask) if flag]
            return {action: 1 / len(legal) for action in legal}

    result = _verify_parallel()
    state = load_hunl_game().new_initial_state()
    for card in (48, 49, 0, 1):
        state.apply_native_action(card)
    board = iter((12, 17, 22, 27))
    while len(state._cards) < 8:
        state.apply_native_action(next(board)) if state.is_chance_node() else state.apply_action(1)
    reach = np.vstack((np.linspace(.2, 1.2, len(HANDS)), np.linspace(1.3, .3, len(HANDS))))
    solver = RiverSweepRangeSearch(state.get_game(), state, reach, BlueprintOracle(Prior(), 50000),
                                  max_raises=0, threads=2, average_delay=0)
    try:
        cards, actual = solver._batch()
        profile, expected = {}, {}
        own = solver.kernels[solver.board].valid.astype(float)
        for card in sorted(solver.board_counts):
            for player in (0, 1):
                pending = {}
                solver._walk(solver.root, player, own, solver.reach[1-player], profile, card, pending)
                for key, arrays in pending.items():
                    if key not in expected:
                        expected[key] = tuple(array.copy() / 48. for array in arrays)
                    else:
                        for total, array in zip(expected[key], arrays):
                            total[:] += array / 48.
        if len(cards) != 48 or len(set(cards)) != 48 or actual.keys() != expected.keys():
            raise AssertionError("Incomplete full public-card enumeration")
        maximum = result["maximum_absolute_error"]
        for key in expected:
            for a, b in zip(actual[key], expected[key]):
                maximum = max(maximum, float(np.max(np.abs(a-b))))
                np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-11)
        compatible = [card for card in cards if card not in (48, 49, 0, 1)]
        np.testing.assert_allclose(len(compatible) / 48. * (48. / 44.), 1., atol=1e-15)
        result.update({"status": "VERIFIED", "maximum_absolute_error": maximum,
                       "public_cards_checked": len(cards), "compatible_deal_rivers": len(compatible),
                       "checks": [*result["checks"], "full48_both_seats_match_serial_numpy",
                                  "44_compatible_rivers_normalize_to_one"]})
    finally:
        solver.close()
    result["admission_reference"] = _verify_admission_reference(
        state, reach, BlueprintOracle(Prior(), 50000))
    result["checks"].append("64_full_sweeps_match_direct_terminal_linear_cfr_reference")
    return result
