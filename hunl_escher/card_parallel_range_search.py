"""Bounded card-parallel full-range turn search with deterministic publication.

Four card workspaces share immutable plans and the frozen strategy profile.
Card/node/private-hand tasks use one persistent team, capped by ``threads``;
there are no nested pools or 48 engine replicas. Independent contributions are
reduced in ascending card order, preserving the established full-sweep update.
Only completed two-seat, 48-card rounds publish learning. River keeps the
existing alternating CFR+ semantics and in-deadline table handoff.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time

import numpy as np

from .modicum import HANDS
from .parallel_range_search import ParallelRangeSearch
from .range_search import RangeSearchLimit
from .search_cfr import SearchBudgetExpired

_LIBRARY = None
_COMPILE_LOCK = threading.Lock()


def native_handoff_reserve(remaining_seconds, table_count):
    """Budget metadata publication inside the existing decision deadline.

    Native execution touches contiguous numeric storage while Python node/view
    metadata can become cold or paged out. The measured 6,348-table handoff took
    about 0.5s locally, with further final handoff overhead, so allow a
    conservative count-scaled margin. This is a
    reserved part of the caller allowance, never an extension of that allowance.
    """
    return min(2., max(.1, max(0, table_count)/3072.), max(0., remaining_seconds)*.25)


def _sources():
    # List every native dependency here. This engine is deliberately standalone.
    return (Path(__file__).with_name("card_parallel_kernel.cpp"),)


def _source_hash():
    digest = hashlib.sha256()
    for path in _sources():
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def _library():
    global _LIBRARY
    with _COMPILE_LOCK:
        if _LIBRARY is not None:
            return _LIBRARY
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            raise RuntimeError("Card-parallel search requires a C++17 compiler")
        flags = ("-std=c++17", "-O3", "-DNDEBUG", "-fPIC", "-shared", "-pthread")
        fingerprint = hashlib.sha256((_source_hash() + os.uname().machine + compiler
                                     + repr(flags)).encode()).hexdigest()[:24]
        directory = Path(tempfile.gettempdir()) / "hunl-card-parallel-kernels"
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"kernel-{fingerprint}.so"
        if not target.exists():
            fd, temporary = tempfile.mkstemp(prefix="building-", suffix=".so", dir=directory)
            os.close(fd)
            try:
                subprocess.run([compiler, *flags, str(_sources()[0]), "-o", temporary],
                               check=True, capture_output=True, text=True, timeout=120)
                os.replace(temporary, target)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        lib = ctypes.CDLL(str(target))
        ptr, integer = ctypes.c_void_p, ctypes.c_int
        lib.hunl_card_parallel_create.argtypes = [integer] * 5 + [ptr] * 2
        lib.hunl_card_parallel_create.restype = ptr
        for name in ("destroy", "shutdown"):
            method = getattr(lib, "hunl_card_parallel_" + name)
            method.argtypes, method.restype = [ptr], None
        lib.hunl_card_parallel_add_table.argtypes = [ptr, integer, integer, ptr, ptr, ptr]
        lib.hunl_card_parallel_add_table.restype = integer
        lib.hunl_card_parallel_table_data.argtypes = [ptr, integer]
        lib.hunl_card_parallel_table_data.restype = ptr
        lib.hunl_card_parallel_add_plan.argtypes = [ptr, integer] + [ptr] * 9 + [integer] * 2
        lib.hunl_card_parallel_add_plan.restype = integer
        lib.hunl_card_parallel_run.argtypes = [ptr, ptr, integer, integer, ctypes.c_double, ptr, integer, integer]
        lib.hunl_card_parallel_run.restype = integer
        lib.hunl_card_parallel_table_state.argtypes = [ptr, ptr, ctypes.c_size_t]
        lib.hunl_card_parallel_table_state.restype = None
        lib.hunl_card_parallel_stats.argtypes = [ptr] * 4 + [ctypes.c_size_t]
        lib.hunl_card_parallel_stats.restype = None
        _LIBRARY = lib
        return lib


def warmup_compiled(*, batch_size=48):
    """Compile before the decision clock; no fallback to a different algorithm."""
    if type(batch_size) is not int or batch_size not in (1, 48):
        raise ValueError("batch_size must be 1 or 48")
    _library()
    return {"compiled_backend": "cpp17_card_parallel_resident_full48" if batch_size == 48 else "cpp17_card_parallel_resident_river_cfr_plus",
            "source_sha256": _source_hash(), "native_dependencies": [p.name for p in _sources()],
            "architecture": os.uname().machine,
            "compiler": shutil.which(os.environ.get("CXX", "c++")),
            "parallelism": ("four bounded card workspaces; card/node/hand tiles on one persistent team"
                            if batch_size == 48 else "river node/hand tiles on one persistent team; alternating CFR+"),
            "max_threads": 16, "public_cards_per_turn_sweep": 48,
            "requested_street_mode": "turn_full48" if batch_size == 48 else "river_alternating_cfr_plus",
            "supported_turn_batch_sizes": [48], "max_concurrent_cards": 4,
            "commit": "one global live/staging bank flip after a complete two-seat update; no learning-table copies"}


class _NativeOwner:
    """Keep table storage alive through any exported NumPy view, even after close.

    Closing joins compute threads immediately. Freeing storage waits until the
    last table view is released, avoiding large close-time copies and dangling
    arrays retained by callers. No reference to the solver creates a cycle.
    """
    def __init__(self, library, handle):
        self.library, self.handle, self.closed = library, handle, False

    def close(self):
        if not self.closed:
            self.library.hunl_card_parallel_shutdown(self.handle)
            self.closed = True

    def __del__(self):
        if getattr(self, "handle", None):
            self.library.hunl_card_parallel_destroy(self.handle)
            self.handle = None


class CardParallelRangeSearch(ParallelRangeSearch):
    """Same sweep game with up to four bounded, concurrent card workspaces.

    The admission bound includes Python/native tables, every retained plan,
    all card-local traversal/contribution arrays and conservative worker scratch.
    The total compute team is ``threads``; ``card_workers`` adds no OS workers.
    """
    def __init__(self, game, public_state, reach, oracle, *, seed=0, max_raises=2,
                 max_nodes=2**31 - 1, average_delay=16, deadline=None,
                 future_initialization="uniform", threads=8, batch_size=48, card_workers=4,
                 max_memory_bytes=16 * 1024**3, shared_cache=None):
        if type(threads) is not int or not 1 <= threads <= 16:
            raise ValueError("threads must be an integer between 1 and 16")
        if type(batch_size) is not int or batch_size not in (1, 48):
            raise ValueError("Card-parallel search requires batch_size=1 or 48 on turn and 1 on river")
        if type(card_workers) is not int or not 1 <= card_workers <= 4:
            raise ValueError("card_workers must be an integer between 1 and 4")
        self.card_workers = card_workers
        self._native_owner = None
        self._resident_bytes = 0
        self._native_tables = []
        self._native_views = []
        self._synchronized_signature = None
        self._native_sync_seconds = 0.
        self._native_sync_passes = 0
        self._native_handoff_reserve_seconds = 0.
        self._native_ids = {}
        self._native_plans = set()
        self._resident_stats = np.zeros(24, dtype=np.uint64)
        self._resident_boards = np.zeros(53, dtype=np.uint64)
        self._round_result = np.zeros(2, dtype=np.int64)
        self._native_calls = 0
        self._abort_after_card = -1  # 48 injects cancellation after staging, before commit
        self._abort_after_seat = -1  # deterministic cancellation injection for tests
        self.native_library = _library()
        # The control's certificate walker has a serial pool with no OS worker
        # threads. Learning uses only the bounded resident native pool below.
        super().__init__(game, public_state, reach, oracle, seed=seed, max_raises=max_raises,
                         max_nodes=max_nodes, average_delay=average_delay, deadline=deadline,
                         future_initialization=future_initialization, threads=1, batch_size=1,
                         max_memory_bytes=max_memory_bytes, shared_cache=shared_cache)
        try:
            self.threads = threads
            self.batch_size = batch_size if self.street == 2 else 1
            self._canonical_cards = np.asarray(sorted(self.board_counts) if self.street == 2 else [52], dtype=np.int32)
            self._fixed_reserve = (32 + 10 * threads) * 1024**2
            self._admit(3 * len(HANDS) * 8 + 65536)
            own = np.ascontiguousarray(self.kernels[self.board].valid, dtype=np.float64)
            handle = self.native_library.hunl_card_parallel_create(
                threads, len(HANDS), self.street, average_delay, card_workers, own.ctypes.data, self.reach.ctypes.data)
            if not handle:
                raise RuntimeError("Unable to create resident native solver")
            self._native_owner = _NativeOwner(self.native_library, handle)
            if self.street == 2 and self.batch_size != 48:
                raise ValueError("Card-parallel turn search requires all 48 public cards")
            self._refresh_native()
            self._admit(0)
        except BaseException:
            self.close()
            raise

    @property
    def _handle(self):
        return self._native_owner.handle

    def _admit(self, extra):
        return super()._admit(int(extra) + self._resident_bytes)

    def _refresh_native(self, *, synchronize=False):
        if self._native_owner is None:
            return
        self.native_library.hunl_card_parallel_stats(self._handle, self._resident_stats.ctypes.data,
            self._resident_boards.ctypes.data, None, 0)
        self._resident_bytes = int(self._resident_stats[3])
        if not synchronize:
            return
        rounds, bank = int(self._resident_stats[0]), int(self._resident_stats[11])
        signature = (rounds, bank, len(self._native_tables))
        if signature == self._synchronized_signature:
            return
        started = time.monotonic()
        self.iterations = rounds
        average_rounds = max(0, rounds-self.average_delay)
        # Full-card turn sweeps and alternating river rounds both publish
        # all learning tables together through the same global bank selection.
        for node, banks in zip(self._native_tables, self._native_views):
            node.regrets, node.strategy_sum = banks[bank]
            node.sweeps, node.average_sweeps = rounds, average_rounds
        if self.street == 2:
            self.board_counts = {card: int(self._resident_boards[card]) for card in self.board_counts}
            self.sample_draw_counts = dict(self.board_counts)
            self.public_samples = int(sum(self.board_counts.values()))
        self._synchronized_signature = signature
        self._native_sync_passes += 1
        self._native_sync_seconds += time.monotonic()-started

    def _register(self, card):
        """Upload each immutable plan and each shared table exactly once."""
        native_card = 52 if card is None else card
        if native_card in self._native_plans:
            return
        started = time.monotonic()
        try:
            packed = self._pack(card)
            missing = [(node, offset) for node, offset in packed["slots"]
                       if node.context not in self._native_ids]
            # Worst-case plan tiles (six per node), vectors, and workspace grow
            # before we query their actual resident byte count. Admission also
            # covers vector growth's temporary old/new overlap.
            estimate = (sum(6 * node.default.nbytes + 1024 for node, _ in missing)
                        + 2 * (self.card_workers if self.street == 2 else 1)
                        * (3 * len(packed["nodes"]) * len(HANDS) * 8
                           + (2 * sum(node.default.nbytes for node, _ in packed["slots"])
                              if self.street == 2 else 0))
                        + len(packed["nodes"]) * 1024 + 65536)
            self._admit(estimate)
            for node, _ in missing:
                self._check()
                identifier = self.native_library.hunl_card_parallel_add_table(self._handle,
                    len(node.actions), node.player, node.default.ctypes.data,
                    node.regrets.ctypes.data, node.strategy_sum.ctypes.data)
                if identifier < 0:
                    raise RangeSearchLimit("Native information-set allocation failed")
                pointer = self.native_library.hunl_card_parallel_table_data(self._handle, identifier)
                buffer = (ctypes.c_double * (6 * node.default.size)).from_address(pointer)
                buffer._native_owner = self._native_owner
                rows = np.ctypeslib.as_array(buffer).reshape(6, *node.default.shape)
                banks = ((rows[1], rows[2]), (rows[4], rows[5]))
                node.default = rows[0]
                node.regrets, node.strategy_sum = banks[int(self._resident_stats[11])]
                self._native_ids[node.context] = identifier
                self._native_tables.append(node)
                self._native_views.append(banks)
            table_at_offset = {offset: self._native_ids[node.context] for node, offset in packed["slots"]}
            ids = np.asarray([table_at_offset[int(n[5])] if n[0] == 1 else -1
                              for n in packed["nodes"]], dtype=np.int32)
            self._check()
            arrays = [packed[name] for name in ("nodes", "children", "cards", "groups", "ranks",
                                               "valid", "order", "starts")]
            result = self.native_library.hunl_card_parallel_add_plan(self._handle, native_card,
                *(a.ctypes.data for a in arrays), ids.ctypes.data, len(packed["nodes"]), packed["depths"])
            if result:
                raise RangeSearchLimit("Native public-plan allocation failed")
            self._native_plans.add(native_card)
        except MemoryError as exc:
            # Python view/container allocation can fail after native storage was
            # created. Stats writes are capacity bounded; shut down this solver
            # rather than trying to resume with incompletely tracked tables.
            self._native_owner.close()
            ParallelRangeSearch.close(self)
            raise RangeSearchLimit("Native table registration exceeded available memory") from exc
        finally:
            self._refresh_native()
            self.tree_preparation_seconds += time.monotonic() - started
        self._admit(0)

    def _run_native(self, iterations):
        """Return status and completed full rounds; publish no partial sweep."""
        self._check()
        remaining = max(0., self.deadline-time.monotonic()) if self.deadline is not None else 86400.
        reserve = native_handoff_reserve(remaining, len(self._native_tables)) if self.deadline is not None else 0.
        seconds = max(0., remaining-reserve)
        self._native_handoff_reserve_seconds += reserve
        self._native_calls += 1
        started = time.monotonic()
        try:
            status = self.native_library.hunl_card_parallel_run(
                self._handle, self._canonical_cards.ctypes.data, len(self._canonical_cards),
                iterations, seconds, self._round_result.ctypes.data,
                self._abort_after_seat, self._abort_after_card)
            return status, int(self._round_result[0]), int(self._round_result[1])
        finally:
            self.traversal_seconds += time.monotonic() - started
            self._refresh_native(synchronize=True)

    def advance(self, iterations, deadline=None):
        if type(iterations) is not int or iterations < 0 or iterations > 2**31 - 1:
            raise ValueError("iterations must be a nonnegative int32")
        if self._closed:
            raise RuntimeError("Solver is closed")
        if deadline is not None:
            self.deadline = deadline
        self.last_stop = "iteration_budget"
        if not iterations:
            return self.diagnostics()
        try:
            # All public plans belong to every turn update. Build once before
            # native learning; deadlines and memory admission cover setup too.
            for card in self._canonical_cards:
                self._register(None if card == 52 else int(card))
            status, _, missing = self._run_native(iterations)
            if status == 1:
                raise SearchBudgetExpired()
            if status == 4:
                raise FloatingPointError("Nonfinite native staged update")
            if status:
                raise RuntimeError(f"Card-parallel native learning failed: status={status}, missing={missing}")
        except (SearchBudgetExpired, RangeSearchLimit, FloatingPointError) as exc:
            self.last_stop = ("deadline" if isinstance(exc, SearchBudgetExpired) else
                              "structural_limit" if isinstance(exc, RangeSearchLimit) else "nonfinite_update")
        finally:
            self._refresh_native(synchronize=True)
        return self.diagnostics()

    def close(self):
        owner = getattr(self, "_native_owner", None)
        if owner is not None:
            self._refresh_native(synchronize=True)
            owner.close()
        super().close()

    def diagnostics(self):
        result = super().diagnostics()
        self._refresh_native()
        result.update({"solver": "card_parallel_full_range_cfr_plus" if self.street == 3
                                 else "card_parallel_full48_linear_cfr",
            "compiled_backend": "cpp17_card_parallel_resident_full48" if self.street == 2 else "cpp17_card_parallel_resident_river_cfr_plus",
            "native_peak_active_workers": int(self._resident_stats[1]),
            "native_worker_tasks": int(self._resident_stats[2]),
            "native_resident_bytes": self._resident_bytes,
            "native_table_allocations": int(self._resident_stats[4]),
            "native_workspace_allocations": int(self._resident_stats[5]),
            "native_pool_dispatches": int(self._resident_stats[6]),
            "native_forward_and_matching_seconds": int(self._resident_stats[7]) / 1e9,
            "native_backward_and_staging_seconds": int(self._resident_stats[8]) / 1e9,
            "native_commit_seconds": int(self._resident_stats[9]) / 1e9,
            "native_main_thread_wait_seconds": int(self._resident_stats[10]) / 1e9,
            "native_learning_calls": self._native_calls,
            "native_sync_seconds": self._native_sync_seconds,
            "native_sync_passes": self._native_sync_passes,
            "native_handoff_reserve_seconds": self._native_handoff_reserve_seconds,
            "native_handoff_policy": "inside caller deadline: min(2s, max(0.1s, tables/3072), remaining/4)",
            "native_cached_plans": len(self._native_plans),
            "native_learning_tables": len(self._native_tables),
            "native_round_loop": True,
            "native_live_bank": "B" if self._resident_stats[11] else "A",
            "native_bank_commits": self.iterations,
            "native_commit_copy_bytes": 0,
            "native_staging_seconds": int(self._resident_stats[12]) / 1e9,
            "native_serial_dispatches": int(self._resident_stats[17]),
            "card_workers": self.card_workers if self.street == 2 else 1,
            "native_card_batches": int(self._resident_stats[18]),
            "native_profile_freeze_seconds": int(self._resident_stats[19]) / 1e9,
            "native_ordered_reduction_seconds": int(self._resident_stats[20]) / 1e9,
            "native_parallel_card_capacity": int(self._resident_stats[21]),
            "native_card_scratch_bytes": int(self._resident_stats[22]),
            "native_card_contexts": int(self._resident_stats[23]),
            "native_nested_worker_pools": False,
            "native_total_worker_limit": self.threads,
            "completed_full_sweeps": self.iterations if self.street == 2 else 0,
            "completed_card_evaluations": 48 * self.iterations if self.street == 2 else 0,
            "completed_seat_evaluations": 96 * self.iterations if self.street == 2 else 0,
            "full_sweep_attempts": int(self._resident_stats[13]) if self.street == 2 else 0,
            "card_work_started": int(self._resident_stats[14]) if self.street == 2 else 0,
            "card_work_finished": int(self._resident_stats[15]) if self.street == 2 else 0,
            "seat_work_finished": int(self._resident_stats[16]) if self.street == 2 else 0,
            "aborted_full_sweeps": max(0, int(self._resident_stats[13]) - self.iterations) if self.street == 2 else 0,
            "staging_storage": "resident alternate bank; one global pointer-selection commit",
            "reduction_order": ("ascending public card; both seats frozen; mean over 48" if self.street == 2
                                else "alternating seat updates with CFR+ clipping"),
            "coverage_unit": "completed full 48-card frozen-profile rounds" if self.street == 2 else "complete alternating CFR+ rounds",
            "memory_accounting": "Python tables plus native resident capacity plus conservative thread/object reserves"})
        return result



def verify_backend():
    """Fixed-work equivalence, independent 64-sweep values, atomic cancellation.

    No game scores enter qualification. These numerical fixtures establish the
    update contract, not playing strength or throughput on production states.
    """
    from .game import load_hunl_game
    from .modicum import BlueprintOracle
    from .combined_range_search import CombinedRangeSearch

    class Prior:
        def action_probabilities_from_view(self, view):
            legal = [i for i, flag in enumerate(view.legal_mask) if flag]
            weights = np.asarray([7. if i == 1 else 1. for i in legal])
            return dict(zip(legal, weights / weights.sum()))

    def state(street):
        result = load_hunl_game().new_initial_state()
        for card in (48, 49, 0, 1):
            result.apply_native_action(card)
        board = iter((12, 17, 22, 27, 32))
        while len(result._cards) < (9 if street == 3 else 8):
            result.apply_native_action(next(board)) if result.is_chance_node() else result.apply_action(1)
        return result

    reach = np.vstack((np.linspace(.2, 1.2, len(HANDS)), np.linspace(1.3, .3, len(HANDS))))
    maximum, checks, timings = 0., [], []
    for street in (2, 3):
        current = state(street)
        reference_type = CombinedRangeSearch
        for threads in (1, 12, 16):
            options = dict(seed=17, max_raises=1 if street == 2 else 2,
                           threads=threads, batch_size=48 if street == 2 else 1, average_delay=2)
            reference = reference_type(current.get_game(), current, reach, BlueprintOracle(Prior(), 50000), **options)
            candidate = CardParallelRangeSearch(current.get_game(), current, reach, BlueprintOracle(Prior(), 50000), **options)
            try:
                # Alternate odd/even live banks, delayed averages and resumed calls.
                for rounds in (1, 2, 3):
                    elapsed = []
                    for solver in (reference, candidate):
                        started = time.monotonic()
                        solver.advance(rounds)
                        elapsed.append(time.monotonic() - started)
                    if candidate.iterations != reference.iterations or candidate.nodes.keys() != reference.nodes.keys():
                        raise AssertionError('Card-parallel table coverage differs')
                    for key, node in candidate.nodes.items():
                        other = reference.nodes[key]
                        for a, b in ((node.regrets, other.regrets), (node.strategy_sum, other.strategy_sum)):
                            maximum = max(maximum, float(np.max(np.abs(a-b))))
                            np.testing.assert_allclose(a, b, atol=2e-9, rtol=2e-11)
                        if (node.sweeps, node.average_sweeps) != (other.sweeps, other.average_sweeps):
                            raise AssertionError('Card-parallel table counters differ')
                    np.testing.assert_allclose(candidate.root_policy(), reference.root_policy(), atol=2e-11, rtol=2e-11)
                if candidate.board_counts != reference.board_counts:
                    raise AssertionError('Public-card coverage differs')
                if street == 3:
                    actual, expected = candidate.river_certificate(), reference.river_certificate()
                    for key in ('search_expected_p0_bb', 'search_nash_conv_bb', 'blueprint_nash_conv_bb'):
                        np.testing.assert_allclose(actual[key], expected[key], atol=2e-9, rtol=2e-11)
                checks.append(f'street_{street}_threads_{threads}_six_round_tables_policy_counters')
                timings.append({'street': street, 'threads': threads, 'measured_final_rounds': 3,
                                'reference_seconds': elapsed[0], 'candidate_seconds': elapsed[1],
                                'candidate_native_commit_copy_bytes': candidate.diagnostics()['native_commit_copy_bytes']})
                # After both parity states, cancellation at the last public card
                # or final seat must expose exactly the previous complete policy.
                for bank_rounds in (0, 1):
                    if bank_rounds:
                        candidate.advance(1)
                    snapshots = {key: (node.regrets.copy(), node.strategy_sum.copy(), node.sweeps)
                                 for key, node in candidate.nodes.items()}
                    saved_iterations, policy = candidate.iterations, candidate.root_policy().copy()
                    for after_staging in (False, True):
                        if after_staging:
                            candidate._abort_after_card = 48
                        elif street == 2:
                            candidate._abort_after_card = 47
                        else:
                            candidate._abort_after_seat = 1
                        stopped = candidate.advance(1)
                        if stopped['stopped_reason'] != 'deadline' or candidate.iterations != saved_iterations:
                            raise AssertionError('Cancelled update was committed')
                        for key, (regrets, sums, count) in snapshots.items():
                            np.testing.assert_array_equal(candidate.nodes[key].regrets, regrets)
                            np.testing.assert_array_equal(candidate.nodes[key].strategy_sum, sums)
                            if candidate.nodes[key].sweeps != count:
                                raise AssertionError('Cancelled update changed a table counter')
                        np.testing.assert_array_equal(candidate.root_policy(), policy)
                        candidate._abort_after_card = candidate._abort_after_seat = -1
                checks.append(f'street_{street}_threads_{threads}_odd_even_bank_cancellation')
            finally:
                candidate.close()
                reference.close()

    # Independent fold/call all-in contraction: compatible hands admit exactly
    # 44 rivers, so direct /44 values must match the kernel's /48 * (48/44).
    current = state(2)
    current.apply_action(current.decision_view().action_menu.index('all_in'))
    candidate = CardParallelRangeSearch(current.get_game(), current, reach, BlueprintOracle(Prior(), 50000),
                                    threads=2, batch_size=48, max_raises=0, average_delay=16)
    try:
        node, player = candidate.root, candidate.root.player
        if set(node.actions) != {0, 1}:
            raise AssertionError('Independent fixture requires a fold/call response')
        payoffs = np.zeros_like(node.default)
        fold, chance = node.children[0], node.children[1]
        payoffs[:, node.actions.index(0)] = (-fold.spent[player] / 100.
            * candidate.kernels[candidate.board].compatible_mass(candidate.reach[1-player]))
        for card in sorted(candidate.board_counts):
            terminal = candidate._chance_child(chance, card)
            payoffs[:, node.actions.index(1)] += candidate._kernel(terminal.board).showdown(
                candidate.reach[1-player], player=player, spent=terminal.spent) / 44.
        regrets, sums = np.zeros_like(node.default), np.zeros_like(node.default)
        for t in range(1, 65):
            positive = np.maximum(regrets, 0.)
            mass = positive.sum(axis=1)
            sigma = np.divide(positive, mass[:, None], out=node.default.copy(), where=mass[:, None] > 0)
            value = (sigma * payoffs).sum(axis=1)
            regrets += t * (payoffs - value[:, None])
            sums += max(0, t-16) * sigma
        result = candidate.advance(64)
        if result['completed_full_sweeps'] != 64 or set(candidate.board_counts.values()) != {64}:
            raise AssertionError('Independent fixture did not complete 64 whole sweeps')
        np.testing.assert_allclose(node.regrets, regrets, atol=1e-8, rtol=1e-11)
        np.testing.assert_allclose(node.strategy_sum, sums, atol=1e-8, rtol=1e-11)
        expected = np.divide(sums, sums.sum(axis=1)[:, None], out=node.default.copy(), where=sums.sum(axis=1)[:, None] > 0)
        np.testing.assert_allclose(candidate.root_policy(), expected, atol=1e-11, rtol=1e-11)
        direct = {'status': 'VERIFIED', 'completed_full_sweeps': 64,
                  'completed_card_evaluations': 64*48, 'completed_seat_evaluations': 64*96,
                  'maximum_regret_error': float(np.max(np.abs(node.regrets-regrets))),
                  'maximum_average_error': float(np.max(np.abs(node.strategy_sum-sums))),
                  'maximum_policy_error': float(np.max(np.abs(candidate.root_policy()-expected)))}
        checks.append('64_full_sweeps_match_direct_blocker_aware_terminal_recurrence')
    finally:
        candidate.close()
    return {'status': 'VERIFIED', 'checks': checks, 'maximum_absolute_error': maximum,
            'absolute_tolerance': 2e-9, 'relative_tolerance': 2e-11,
            'admission_reference': direct, 'fixed_work_timings': timings,
            'qualification': 'numerical fixtures only; allocation qualification uses loaded P368 separately'}
