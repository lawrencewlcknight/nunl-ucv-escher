"""Resident native learning with the exact single-card ParallelRangeSearch game.

Python constructs public trees and consumes NumPy's original chance stream.
C++ owns reusable contiguous learning tables, traversal scratch, and the entire
round loop. Missing sampled boards return to Python for lazy preparation, then
the same buffered chance sequence resumes. No learning crosses a solve.
"""
from __future__ import annotations

import copy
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
_DRAW_CHUNK = 64


def _sources():
    # List every native dependency here. This engine is deliberately standalone.
    return (Path(__file__).with_name("throughput_kernel.cpp"),)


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
            raise RuntimeError("Throughput search requires a C++17 compiler")
        flags = ("-std=c++17", "-O3", "-DNDEBUG", "-fPIC", "-shared", "-pthread")
        fingerprint = hashlib.sha256((_source_hash() + os.uname().machine + compiler
                                     + repr(flags)).encode()).hexdigest()[:24]
        directory = Path(tempfile.gettempdir()) / "hunl-throughput-kernels"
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
        lib.hunl_throughput_create.argtypes = [integer] * 4 + [ptr] * 2
        lib.hunl_throughput_create.restype = ptr
        for name in ("destroy", "shutdown"):
            method = getattr(lib, "hunl_throughput_" + name)
            method.argtypes, method.restype = [ptr], None
        lib.hunl_throughput_add_table.argtypes = [ptr, integer, integer, ptr, ptr, ptr]
        lib.hunl_throughput_add_table.restype = integer
        lib.hunl_throughput_table_data.argtypes = [ptr, integer]
        lib.hunl_throughput_table_data.restype = ptr
        lib.hunl_throughput_add_plan.argtypes = [ptr, integer] + [ptr] * 9 + [integer] * 2
        lib.hunl_throughput_add_plan.restype = integer
        lib.hunl_throughput_run.argtypes = [ptr, ptr, integer, ctypes.c_double, ptr, integer]
        lib.hunl_throughput_run.restype = integer
        lib.hunl_throughput_stats.argtypes = [ptr] * 4
        lib.hunl_throughput_stats.restype = None
        _LIBRARY = lib
        return lib


def warmup_compiled():
    """Compile before the decision clock; no fallback to a different algorithm."""
    _library()
    return {"compiled_backend": "cpp17_resident_throughput_full_range",
            "source_sha256": _source_hash(), "native_dependencies": [p.name for p in _sources()],
            "architecture": os.uname().machine,
            "compiler": shutil.which(os.environ.get("CXX", "c++")),
            "parallelism": "coalesced public-node and private-hand tiles; resident native round loop",
            "max_threads": 16, "batch_size": 1}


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
            self.library.hunl_throughput_shutdown(self.handle)
            self.closed = True

    def __del__(self):
        if getattr(self, "handle", None):
            self.library.hunl_throughput_destroy(self.handle)
            self.handle = None


class ThroughputRangeSearch(ParallelRangeSearch):
    """Same game, priors and averaging as the control, with resident learning.

    The 16 GiB admission bound conservatively includes the Python tables even
    after their payload has moved into native storage. It also reserves native
    thread scratch and accounts for all retained board plans and workspace.
    """
    def __init__(self, game, public_state, reach, oracle, *, seed=0, max_raises=2,
                 max_nodes=2**31 - 1, average_delay=16, deadline=None,
                 future_initialization="uniform", threads=16, batch_size=1,
                 max_memory_bytes=16 * 1024**3, shared_cache=None):
        if type(threads) is not int or not 1 <= threads <= 16:
            raise ValueError("threads must be an integer between 1 and 16")
        if type(batch_size) is not int or batch_size != 1:
            raise ValueError("Throughput search preserves batch_size=1")
        self._native_owner = None
        self._resident_bytes = 0
        self._native_tables = []
        self._native_ids = {}
        self._native_plans = set()
        self._resident_stats = np.zeros(11, dtype=np.uint64)
        self._resident_boards = np.zeros(53, dtype=np.uint64)
        self._round_result = np.zeros(2, dtype=np.int64)
        self._native_calls = 0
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
            self._fixed_reserve = (32 + 10 * threads) * 1024**2
            self._admit(3 * len(HANDS) * 8 + 65536)
            own = np.ascontiguousarray(self.kernels[self.board].valid, dtype=np.float64)
            handle = self.native_library.hunl_throughput_create(
                threads, len(HANDS), self.street, average_delay, own.ctypes.data, self.reach.ctypes.data)
            if not handle:
                raise RuntimeError("Unable to create resident native solver")
            self._native_owner = _NativeOwner(self.native_library, handle)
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
        sweeps = np.empty((len(self._native_tables), 2), dtype=np.uint64) if synchronize else None
        self.native_library.hunl_throughput_stats(self._handle, self._resident_stats.ctypes.data,
            self._resident_boards.ctypes.data, None if sweeps is None else sweeps.ctypes.data)
        self._resident_bytes = int(self._resident_stats[3])
        if synchronize:
            self.iterations = int(self._resident_stats[0])
            for node, row in zip(self._native_tables, sweeps):
                node.sweeps, node.average_sweeps = map(int, row)
            if self.street == 2:
                self.board_counts = {card: int(self._resident_boards[card]) for card in self.board_counts}
                self.sample_draw_counts = dict(self.board_counts)
                self.public_samples = int(sum(self.board_counts.values()))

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
                        + 2 * 3 * len(packed["nodes"]) * len(HANDS) * 8
                        + len(packed["nodes"]) * 1024 + 65536)
            self._admit(estimate)
            for node, _ in missing:
                self._check()
                identifier = self.native_library.hunl_throughput_add_table(self._handle,
                    len(node.actions), node.player, node.default.ctypes.data,
                    node.regrets.ctypes.data, node.strategy_sum.ctypes.data)
                if identifier < 0:
                    raise RangeSearchLimit("Native information-set allocation failed")
                pointer = self.native_library.hunl_throughput_table_data(self._handle, identifier)
                buffer = (ctypes.c_double * (6 * node.default.size)).from_address(pointer)
                buffer._native_owner = self._native_owner
                rows = np.ctypeslib.as_array(buffer).reshape(6, *node.default.shape)
                node.default, node.regrets, node.strategy_sum = rows[0], rows[1], rows[2]
                self._native_ids[node.context] = identifier
                self._native_tables.append(node)
            table_at_offset = {offset: self._native_ids[node.context] for node, offset in packed["slots"]}
            ids = np.asarray([table_at_offset[int(n[5])] if n[0] == 1 else -1
                              for n in packed["nodes"]], dtype=np.int32)
            self._check()
            arrays = [packed[name] for name in ("nodes", "children", "cards", "groups", "ranks",
                                               "valid", "order", "starts")]
            result = self.native_library.hunl_throughput_add_plan(self._handle, native_card,
                *(a.ctypes.data for a in arrays), ids.ctypes.data, len(packed["nodes"]), packed["depths"])
            if result:
                raise RangeSearchLimit("Native public-plan allocation failed")
            self._native_plans.add(native_card)
        finally:
            self._refresh_native()
            self.tree_preparation_seconds += time.monotonic() - started
        self._admit(0)

    def _run_native(self, cards):
        """Return (status, complete prefix, missing card); no per-round copies."""
        self._check()
        seconds = max(0., self.deadline - time.monotonic()) if self.deadline is not None else 86400.
        self._native_calls += 1
        started = time.monotonic()
        try:
            status = self.native_library.hunl_throughput_run(self._handle, cards.ctypes.data,
                len(cards), seconds, self._round_result.ctypes.data, self._abort_after_seat)
            return status, int(self._round_result[0]), int(self._round_result[1])
        finally:
            self.traversal_seconds += time.monotonic() - started

    def advance(self, iterations, deadline=None):
        if type(iterations) is not int or iterations < 0:
            raise ValueError("iterations must be a nonnegative integer")
        if self._closed:
            raise RuntimeError("Solver is closed")
        if deadline is not None:
            self.deadline = deadline
        self.last_stop = "iteration_budget"
        completed = 0
        # River can execute the entire cap in one native call with a bounded
        # int32 input buffer. Turn draws stay bounded independently of the cap.
        try:
            while completed < iterations:
                self._check()
                count = min(iterations - completed, _DRAW_CHUNK if self.street == 2 else 1048576)
                rng = copy.deepcopy(self.rng.bit_generator.state)
                self._admit(count * 4)
                cards = np.asarray([int(self.rng.choice(tuple(self.board_counts))) for _ in range(count)]
                                   if self.street == 2 else np.full(count, 52, dtype=np.int32), dtype=np.int32)
                offset = 0
                try:
                    while offset < count:
                        status, done, missing = self._run_native(cards[offset:])
                        offset += done
                        completed += done
                        if status == 3:
                            self._register(None if missing == 52 else missing)
                        elif status == 1:
                            raise SearchBudgetExpired()
                        elif status == 4:
                            raise FloatingPointError("Nonfinite native staged update")
                        elif status:
                            raise RuntimeError("Resident native learning failed")
                finally:
                    if offset != count and self.street == 2:
                        self.rng.bit_generator.state = rng
                        # Match the original stream exactly, including uint32
                        # buffering in NumPy's bit generator after odd draws.
                        for _ in range(offset):
                            self.rng.choice(tuple(self.board_counts))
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
        result.update({"solver": "throughput_full_range_cfr_plus" if self.street == 3
                                 else "throughput_single_card_linear_cfr",
            "compiled_backend": "cpp17_resident_throughput_full_range",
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
            "native_cached_plans": len(self._native_plans),
            "native_learning_tables": len(self._native_tables),
            "native_round_loop": True,
            "memory_accounting": "Python tables plus native resident capacity plus conservative thread/object reserves"})
        return result


def verify_backend():
    """Short fixed-work preflight against the unchanged parallel control."""
    from .game import load_hunl_game
    from .modicum import BlueprintOracle

    class Prior:
        def action_probabilities_from_view(self, view):
            legal = [i for i, flag in enumerate(view.legal_mask) if flag]
            weights = np.asarray([7. if i == 1 else 1. for i in legal])
            return dict(zip(legal, weights / weights.sum()))

    def state(street):
        s = load_hunl_game().new_initial_state()
        for card in (48, 49, 0, 1):
            s.apply_native_action(card)
        board = iter((12, 17, 22, 27, 32))
        while len(s._cards) < (9 if street == 3 else 8):
            s.apply_native_action(next(board)) if s.is_chance_node() else s.apply_action(1)
        return s

    maximum, checks, timings = 0., [], []
    rounds, max_raises = 64, 2
    reach = np.vstack((np.linspace(.2, 1.2, len(HANDS)), np.linspace(1.3, .3, len(HANDS))))
    for street in (2, 3):
        for threads in (1, 16):
            s = state(street)
            kwargs = dict(seed=17, max_raises=max_raises, threads=threads, batch_size=1, average_delay=16, shared_cache={})
            control = ParallelRangeSearch(s.get_game(), s, reach, BlueprintOracle(Prior(), 50000), **kwargs)
            candidate = ThroughputRangeSearch(s.get_game(), s, reach, BlueprintOracle(Prior(), 50000), **kwargs)
            try:
                # Prepare the identical sampled boards outside measured learning.
                rng = np.random.default_rng(17)
                cards = [int(rng.choice(tuple(control.board_counts))) for _ in range(rounds)] if street == 2 else [None]
                for card in dict.fromkeys(cards):
                    control._pack(card)
                    candidate._register(card)
                times = []
                for solver in (control, candidate):
                    start = time.perf_counter()
                    solver.advance(rounds)
                    times.append(time.perf_counter() - start)
                if candidate.iterations != control.iterations or candidate.nodes.keys() != control.nodes.keys():
                    raise AssertionError("Resident control coverage differs")
                if candidate.rng.bit_generator.state != control.rng.bit_generator.state:
                    raise AssertionError("Resident chance stream differs")
                if candidate.board_counts != control.board_counts or candidate.sample_draw_counts != control.sample_draw_counts:
                    raise AssertionError("Resident board counters differ")
                for key, node in candidate.nodes.items():
                    other = control.nodes[key]
                    for a, b in ((node.regrets, other.regrets), (node.strategy_sum, other.strategy_sum)):
                        maximum = max(maximum, float(np.max(np.abs(a-b))))
                        np.testing.assert_array_equal(a, b)
                    if (node.sweeps, node.average_sweeps) != (other.sweeps, other.average_sweeps):
                        raise AssertionError("Resident table counters differ")
                np.testing.assert_allclose(candidate.root_policy(), control.root_policy(), atol=2e-11, rtol=2e-11)
                if street == 3:
                    expected, actual = control.river_certificate(), candidate.river_certificate()
                    for key in ("search_expected_p0_bb", "search_nash_conv_bb", "blueprint_nash_conv_bb"):
                        np.testing.assert_allclose(actual[key], expected[key], atol=2e-10, rtol=2e-11)
                checks.append(f"street_{street}_threads_{threads}_{rounds}_round_exact_tables_policy_counters_rng")
                timings.append({"street": street, "threads": threads, "rounds": rounds, "max_raises": max_raises,
                    "control_seconds": times[0], "candidate_seconds": times[1],
                    "speedup": times[0] / max(times[1], 1e-12),
                    "candidate_native_calls": candidate.diagnostics()["native_learning_calls"]})
            finally:
                control.close()
                candidate.close()
    return {"status": "VERIFIED", "checks": checks, "absolute_tolerance": 2e-10,
            "relative_tolerance": 2e-11, "maximum_absolute_error": maximum,
            "fixed_work_timings": timings,
            "timing_scope": "64 rounds with max_raises=2 after tree preparation; startup engineering evidence, not a strength claim"}
