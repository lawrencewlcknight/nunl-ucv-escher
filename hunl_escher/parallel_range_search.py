"""Compiled parallel version of the original advanced-search terminal game.

River alternates CFR+ seats exactly as RangeSearch. Turn minibatches evaluate
independent public river draws against one frozen profile, average the signed
counterfactual updates, and commit ONE linear-CFR update round. Both seats and
all samples must finish before any learning is committed. Public draws are not
misreported as sequential solver iterations or independent coverage updates.

Trees start at the current decision, retain the original restricted menu and
uniform future-river initialisation. No richer/persistent strategic rules are
imported from PersistentRangeSearch; only its exact factored neural encoder is
reused. Public kernels/predictions may be cached, but regrets never cross solves.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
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

from .modicum import HANDS, HAND_ARRAY, public_context
from .persistent_range_search import PersistentRangeSearch
from .range_search import HandKernel, RangeSearch, RangeSearchLimit
from .search_cfr import SearchBudgetExpired


_LIBRARY = None
_COMPILE_LOCK = threading.Lock()
_CACHE_LIMIT = 128 * 1024**2


def _library():
    global _LIBRARY
    with _COMPILE_LOCK:
        if _LIBRARY is not None:
            return _LIBRARY
        source = Path(__file__).with_name("parallel_kernel.cpp")
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            raise RuntimeError("Parallel search requires a C++17 compiler")
        fingerprint = hashlib.sha256(source.read_bytes() + os.uname().machine.encode()
                                     + compiler.encode()).hexdigest()[:24]
        directory = Path(tempfile.gettempdir()) / "hunl-parallel-kernels"
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"kernel-{fingerprint}.so"
        if not target.exists():
            fd, temporary = tempfile.mkstemp(prefix="building-", suffix=".so", dir=directory)
            os.close(fd)
            try:
                subprocess.run([compiler, "-std=c++17", "-O3", "-DNDEBUG", "-fPIC", "-shared",
                                "-pthread", str(source), "-o", temporary], check=True,
                               capture_output=True, text=True, timeout=120)
                os.replace(temporary, target)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        lib = ctypes.CDLL(str(target))
        lib.hunl_parallel_create.argtypes = [ctypes.c_int]
        lib.hunl_parallel_create.restype = ctypes.c_void_p
        lib.hunl_parallel_destroy.argtypes = [ctypes.c_void_p]
        lib.hunl_parallel_destroy.restype = None
        lib.hunl_parallel_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.hunl_parallel_stats.restype = None
        lib.hunl_parallel_walk.argtypes = ([ctypes.c_void_p] * 12 + [ctypes.c_int] * 5
                                         + [ctypes.c_double] * 2 + [ctypes.c_void_p] * 5)
        lib.hunl_parallel_walk.restype = ctypes.c_int
        _LIBRARY = lib
        return lib


def warmup_compiled():
    """Fail-closed worker-startup compilation outside any decision clock."""
    _library()
    source = Path(__file__).with_name("parallel_kernel.cpp")
    return {"compiled_backend": "cpp17_parallel_full_range",
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "architecture": os.uname().machine,
            "compiler": shutil.which(os.environ.get("CXX", "c++")),
            "parallelism": "bounded native pool across independent public nodes; optional frozen-card batches"}


def _numeric_bytes(value, seen=None):
    """Conservative payload count; avoids double-counting shared objects."""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return 0
    seen.add(id(value))
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if hasattr(value, "numel") and hasattr(value, "element_size"):
        return int(value.numel() * value.element_size())
    if isinstance(value, HandKernel):
        return _numeric_bytes(vars(value), seen)
    if isinstance(value, dict):
        return sum(_numeric_bytes(item, seen) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_numeric_bytes(item, seen) for item in value)
    return 0


class ParallelRangeSearch(RangeSearch):
    """Exact full-range solver with explicit working-memory admission checks.

    The memory bound covers numeric tables, packed trees, staged updates,
    native working arrays, shared caches and conservative object/thread/scratch
    reserves. It is not a cap on the surrounding Python/Torch process RSS.
    """
    def __init__(self, game, public_state, reach, oracle, *, seed=0, max_raises=2,
                 max_nodes=2**31 - 1, average_delay=16, deadline=None,
                 future_initialization="uniform", threads=16, batch_size=1,
                 max_memory_bytes=16 * 1024**3, shared_cache=None):
        if type(threads) is not int or not 1 <= threads <= 256:
            raise ValueError("threads must be an integer between 1 and 256")
        if type(batch_size) is not int or not 1 <= batch_size <= 48:
            raise ValueError("batch_size must be an integer between 1 and 48")
        if type(max_memory_bytes) is not int or max_memory_bytes < 1:
            raise ValueError("max_memory_bytes must be a positive integer")
        if future_initialization != "uniform":
            raise ValueError("This experiment preserves uniform future-river initialisation")
        self.library = _library()
        self.threads, self.batch_size = threads, batch_size
        self.max_memory_bytes = max_memory_bytes
        self.shared_cache = {} if shared_cache is None else shared_cache
        for key in ("kernels", "blueprint", "neural_public_boards"):
            self.shared_cache.setdefault(key, {})
        self._table_bytes = 0
        self._packed = {}
        self._packed_bytes = 0
        self._cache_bytes = _numeric_bytes(self.shared_cache)
        self._peak_memory = 0
        self._fixed_reserve = (32 + 10 * threads) * 1024**2
        self.tree_preparation_seconds = 0.
        self.traversal_seconds = 0.
        self.public_samples = 0
        self.sample_draw_counts = {}
        self.cache_hits = 0
        self._pool = None
        self._executor = None
        self._closed = False
        self._native_stats = np.zeros(2, dtype=np.uint64)
        self._admit(0)
        try:
            self._pool = self.library.hunl_parallel_create(threads)
            if not self._pool:
                raise RuntimeError("Unable to create bounded native solver pool")
            self._executor = ThreadPoolExecutor(max_workers=min(batch_size, threads)) if threads > 1 else None
            started = time.monotonic()
            super().__init__(game, public_state, reach, oracle, seed=seed, max_raises=max_raises,
                             max_nodes=max_nodes, average_delay=average_delay, deadline=deadline,
                             future_initialization=future_initialization)
            self.tree_preparation_seconds += time.monotonic() - started
            self.sample_draw_counts = {card: 0 for card in self.board_counts}
            self.shared_cache["kernels"].update(self.kernels)
            self._refresh_cache()
        except BaseException:
            self.close()
            raise

    def close(self):
        if self._closed:
            return
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        if self._pool is not None:
            self.library.hunl_parallel_stats(self._pool, self._native_stats.ctypes.data)
            self.library.hunl_parallel_destroy(self._pool)
            self._pool = None
        self._closed = True

    def _admit(self, extra):
        estimate = (self._fixed_reserve + self._table_bytes + self._packed_bytes + self._cache_bytes
                    + getattr(self, "node_count", 0) * 4096 + int(extra))
        if estimate > self.max_memory_bytes:
            raise RangeSearchLimit(f"Parallel solver exceeds max_memory_bytes={self.max_memory_bytes}")
        self._peak_memory = max(self._peak_memory, estimate)
        return estimate

    def _check(self):
        super()._check()
        self._admit(0)

    def _refresh_cache(self):
        self._cache_bytes = _numeric_bytes(self.shared_cache)
        if self._cache_bytes > _CACHE_LIMIT:
            # These are recomputable immutable predictions, not learned regrets.
            self.shared_cache["blueprint"].clear()
            self.shared_cache["neural_public_boards"].clear()
            self.shared_cache["kernels"] = dict(getattr(self, "kernels", {}))
            self._cache_bytes = _numeric_bytes(self.shared_cache)
        self._admit(0)

    def _kernel(self, board):
        board = tuple(board)
        if board not in self.kernels:
            cached = self.shared_cache["kernels"].get(board)
            if cached is None:
                self._check()
                # Rank construction uses bounded arrays (H <= 1326).
                self._admit(8 * 1024**2)
                cached = HandKernel(board)
                self.shared_cache["kernels"][board] = cached
            else:
                self.cache_hits += 1
            self.kernels[board] = cached
            self._refresh_cache()
        self._check()
        return self.kernels[board]

    def _default(self, view, actions):
        required = 3 * len(HANDS) * len(actions) * 8
        self._admit(required + 8 * 1024**2)
        self._table_bytes += required
        mask = self._kernel(view.board_cards).valid
        rows = np.full((len(HANDS), len(actions)), 1 / len(actions), dtype=np.float64)
        if view.street == self.street:
            context = public_context(view)
            cached = self.shared_cache["blueprint"].get(context)
            if cached is not None and cached[0] == actions:
                self.cache_hits += 1
                return cached[1].copy()
            indices = np.flatnonzero(mask)
            fast = PersistentRangeSearch._factored_blueprint(self, view, indices)
            if fast is not None:
                rows[indices] = fast[:, actions]
            else:
                predictions = []
                for start in range(0, len(indices), 256):
                    self._check()
                    predictions.extend(self.oracle.many([replace(view, hole_cards=HANDS[i])
                        for i in indices[start:start + 256]]))
                rows[indices] = [[row.get(action, 0.) for action in actions] for row in predictions]
        if not np.isfinite(rows).all() or (rows < 0).any():
            raise ValueError("Invalid initial policy probabilities")
        mass = rows.sum(axis=1)
        if (mass[mask] <= 0).any():
            raise RangeSearchLimit("Initial policy has zero mass on the restricted menu")
        rows /= np.where(mass > 0, mass, 1.)[:, None]
        rows[~mask] = 0
        if view.street == self.street:
            self.shared_cache["blueprint"][public_context(view)] = (actions, rows.copy())
            self._refresh_cache()
        self._check()
        return rows

    def _chance_child(self, node, card):
        before = self._table_bytes
        try:
            return super()._chance_child(node, card)
        except (SearchBudgetExpired, RangeSearchLimit):
            self._table_bytes = before
            raise

    def _prepare(self, node, card):
        if node.kind == "chance":
            self._prepare(self._chance_child(node, card), card)
        elif node.kind == "decision":
            for child in node.children.values():
                self._prepare(child, card)

    def _pack(self, card):
        if card in self._packed:
            return self._packed[card]
        self._prepare(self.root, card)
        records, children, slots, boards, levels = [], [], [], [], []
        offset = 0
        def visit(node, depth):
            nonlocal offset
            self._check()
            board = (*node.board, card) if node.kind == "chance" else node.board
            if board not in boards:
                boards.append(board)
            k = boards.index(board)
            index = len(records)
            records.append(None)
            while len(levels) <= depth:
                levels.append([])
            levels[depth].append(index)
            if node.kind == "terminal":
                records[index] = [0, -1 if node.folder is None else node.folder, k, 0, 0, 0, *node.spent]
                return index
            next_nodes = ([node.children[card]] if node.kind == "chance"
                          else [node.children[a] for a in node.actions])
            start, slot = len(children), offset
            children.extend([0] * len(next_nodes))
            if node.kind == "decision":
                offset += node.default.size
                slots.append((node, slot))
            records[index] = [2 if node.kind == "chance" else 1, node.player, k,
                              start, len(next_nodes), slot, 0, 0]
            for i, child in enumerate(next_nodes):
                children[start + i] = visit(child, depth + 1)
            return index
        visit(self.root, 0)
        kernels = [self._kernel(board) for board in boards]
        self._admit(len(records) * 256 + len(boards) * len(HANDS) * 8)
        packed = {"nodes": np.asarray(records, dtype=np.int64),
                  "children": np.asarray(children, dtype=np.int32),
                  "cards": np.asarray(HAND_ARRAY, dtype=np.int32),
                  "groups": np.asarray([k.groups if k.groups is not None else np.zeros(len(HANDS))
                                        for k in kernels], dtype=np.int32),
                  "ranks": np.asarray([k.rank_count for k in kernels], dtype=np.int32),
                  "valid": np.asarray([k.valid for k in kernels], dtype=np.uint8),
                  "order": np.asarray([i for level in levels for i in level], dtype=np.int32),
                  "starts": np.asarray([0, *np.cumsum([len(level) for level in levels])], dtype=np.int32),
                  "slots": slots, "size": offset, "depths": len(levels)}
        self._packed[card] = packed
        self._packed_bytes += sum(v.nbytes for v in packed.values() if isinstance(v, np.ndarray))
        self._admit(0)
        return packed

    @staticmethod
    def _working_bytes(packed):
        # sigma, both seats' delta/average, reduction/staged updates and two
        # provisional river profiles; workspace holds reach/reach/value per node.
        return (12 * packed["size"] * 8 + 3 * len(packed["nodes"]) * len(HANDS) * 8
                + len(packed["nodes"]) * 8 + 8 * len(HANDS) * 8)

    def _compiled_walk(self, packed, player, profile, *, own=None, opponent=None,
                       best_response=False, deadline=None, workspace=None):
        self._check()
        if workspace is None:
            self._admit(self._working_bytes(packed))
        sigma = np.empty(packed["size"], dtype=np.float64)
        for node, offset in packed["slots"]:
            rows = profile.get(node.context)
            if rows is None:
                rows = self._matching(node)
            sigma[offset:offset + node.default.size] = rows.ravel()
        root_valid = self.kernels[self.board].valid.astype(np.float64)
        own = np.ascontiguousarray(root_valid if own is None else own, dtype=np.float64)
        opponent = np.ascontiguousarray(self.reach[1-player] if opponent is None else opponent,
                                        dtype=np.float64)
        delta, average = np.zeros_like(sigma), np.zeros_like(sigma)
        if workspace is None:
            workspace = (np.empty((3, len(packed["nodes"]), len(HANDS))),
                         np.empty(len(packed["nodes"])))
        values = np.empty(len(HANDS))
        end = self.deadline if deadline is None else deadline
        seconds = max(0., end - time.monotonic()) if end is not None else 86400.
        arrays = [packed[name] for name in ("nodes", "children", "cards", "groups", "ranks", "valid",
                                           "order", "starts")]
        arrays.extend((sigma, own, opponent))
        result = self.library.hunl_parallel_walk(self._pool, *(a.ctypes.data for a in arrays),
            len(packed["nodes"]), len(HANDS), packed["depths"], player, int(best_response),
            48/44 if self.street == 2 else 1., seconds, delta.ctypes.data, average.ctypes.data,
            workspace[0].ctypes.data, workspace[1].ctypes.data, values.ctypes.data)
        if result == 1:
            raise SearchBudgetExpired()
        if result:
            raise RuntimeError("Compiled parallel terminal traversal failed")
        if not all(np.isfinite(a).all() for a in (delta, average, values)):
            raise FloatingPointError("Nonfinite compiled parallel update")
        pending = {node.context: (delta[offset:offset + node.default.size].reshape(node.default.shape),
                                 average[offset:offset + node.default.size].reshape(node.default.shape))
                   for node, offset in packed["slots"] if node.player == player}
        return values, pending

    def _pair(self, packed):
        workspace = (np.empty((3, len(packed["nodes"]), len(HANDS))), np.empty(len(packed["nodes"])))
        _, first = self._compiled_walk(packed, 0, {}, workspace=workspace)
        profile = {}
        if self.street == 3:
            for key, (delta, _) in first.items():
                node = self.nodes[key]
                profile[key] = self._matching(node, np.maximum(node.regrets + delta, 0))
        _, second = self._compiled_walk(packed, 1, profile, workspace=workspace)
        return {**first, **second}

    def _batch(self, count=None, *, cards=None):
        count = self.batch_size if count is None else count
        if cards is None:
            cards = ([int(self.rng.choice(tuple(self.board_counts))) for _ in range(count)]
                     if self.street == 2 else [None])
        if not cards or (self.street == 3 and cards != [None]):
            raise ValueError("Invalid public-card batch")
        started = time.monotonic()
        try:
            packed = [self._pack(card) for card in cards]
            # Check the whole batch BEFORE submitting any work or allocating its
            # native scratch. Duplicate draws require independent scratch too.
            self._admit(sum(self._working_bytes(item) for item in packed))
        finally:
            self.tree_preparation_seconds += time.monotonic() - started
        started = time.monotonic()
        try:
            if self._executor is None or len(packed) == 1:
                results = [self._pair(item) for item in packed]
            else:
                futures = [self._executor.submit(self._pair, item) for item in packed]
                results, failure = [], None
                for future in futures:
                    try:
                        results.append(future.result())
                    except BaseException as exc:
                        failure = exc
                if failure is not None:
                    raise failure
            self._check()
            updates = {}
            for pending in results:
                for key, (delta, average) in pending.items():
                    if key not in updates:
                        updates[key] = (delta.copy() / len(cards), average.copy() / len(cards))
                    else:
                        updates[key][0][:] += delta / len(cards)
                        updates[key][1][:] += average / len(cards)
            self._check()
            return cards, updates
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
        for _ in range(iterations):
            rng = copy.deepcopy(self.rng.bit_generator.state)
            try:
                self._check()
                cards, updates = self._batch()
                t = self.iterations + 1
                weight = max(0, t - self.average_delay)
                staged = {}
                for key, (delta, average) in updates.items():
                    self._check()
                    node = self.nodes[key]
                    regrets = (np.maximum(node.regrets + delta, 0) if self.street == 3
                               else node.regrets + t * delta)
                    sums = node.strategy_sum + weight * average
                    if not np.isfinite(regrets).all() or not np.isfinite(sums).all():
                        raise FloatingPointError("Nonfinite staged update")
                    staged[key] = (regrets, sums)
                self._check()
            except (SearchBudgetExpired, RangeSearchLimit, FloatingPointError) as exc:
                self.rng.bit_generator.state = rng
                self.last_stop = ("deadline" if isinstance(exc, SearchBudgetExpired) else
                                  "structural_limit" if isinstance(exc, RangeSearchLimit) else "nonfinite_update")
                break
            # All expensive arithmetic and checks precede this pointer-only
            # commit. Neither partial seats nor partial batches become policies.
            for key, (regrets, sums) in staged.items():
                node = self.nodes[key]
                node.regrets, node.strategy_sum = regrets, sums
                node.sweeps += 1
                node.average_sweeps += int(weight > 0)
            self.iterations = t
            if self.street == 2:
                self.public_samples += len(cards)
                for card in set(cards):
                    self.board_counts[card] += 1
                for card in cards:
                    self.sample_draw_counts[card] += 1
        return self.diagnostics()

    def river_certificate(self, deadline=None):
        if self.street != 3:
            raise ValueError("An exact river certificate requires a river root")
        started, old_deadline = time.monotonic(), self.deadline
        if deadline is not None:
            self.deadline = deadline
        try:
            packed = self._pack(None)
            self._admit(self._working_bytes(packed))
            result = {}
            for label, profile in (("search", {key: self._average(n) for key, n in self.nodes.items()}),
                                   ("blueprint", {key: n.default for key, n in self.nodes.items()})):
                value, _ = self._compiled_walk(packed, 0, profile)
                expected = float(self.reach[0] @ value / self.joint_mass)
                best = []
                for player in (0, 1):
                    values, _ = self._compiled_walk(packed, player, profile, best_response=True)
                    best.append(float(self.reach[player] @ values / self.joint_mass))
                if sum(best) < -1e-8:
                    raise FloatingPointError("Negative restricted-game NashConv")
                result[f"{label}_expected_p0_bb"] = expected
                result[f"{label}_best_response_values_bb"] = best
                result[f"{label}_nash_conv_bb"] = max(0., sum(best))
            self._check()
        except SearchBudgetExpired:
            return None
        finally:
            self.deadline = old_deadline
        result.update({"status": "complete", "scope": "exact full-range restricted terminal river continuation game",
                       "root_private_hands": int(self.kernels[self.board].valid.sum()),
                       "compatible_joint_mass": self.joint_mass,
                       "nash_conv_change_bb": result["search_nash_conv_bb"] - result["blueprint_nash_conv_bb"],
                       "elapsed_seconds": time.monotonic() - started})
        return result

    def diagnostics(self):
        # Parent diagnostics calls _kernel and cannot be used after expiry.
        counts = list(self.board_counts.values()) if self.street == 2 else []
        valid = self.kernels[self.board].valid
        if self._pool is not None:
            self.library.hunl_parallel_stats(self._pool, self._native_stats.ctypes.data)
        return {"solver": "parallel_full_range_cfr_plus" if self.street == 3 else "parallel_minibatch_linear_cfr",
                "compiled_backend": "cpp17_parallel_full_range", "threads_per_decision": self.threads,
                "native_peak_active_workers": int(self._native_stats[0]),
                "native_worker_tasks": int(self._native_stats[1]),
                "iterations": self.iterations, "update_rounds": self.iterations,
                "public_samples": self.public_samples, "public_card_evaluations": self.public_samples,
                "batch_size": self.batch_size if self.street == 2 else 1,
                "root_sweeps": self.root.sweeps, "root_average_sweeps": self.root.average_sweeps,
                "root_private_hands": int(valid.sum()), "root_hand_updates": self.root.sweeps * int(valid.sum()),
                "decision_nodes": len(self.nodes), "tree_nodes": self.node_count,
                "table_bytes": self._table_bytes, "packed_bytes": self._packed_bytes,
                "shared_cache_bytes": self._cache_bytes, "peak_accounted_memory_bytes": self._peak_memory,
                "max_memory_bytes": self.max_memory_bytes, "average_delay": self.average_delay,
                "tree_preparation_seconds": self.tree_preparation_seconds,
                "traversal_seconds": self.traversal_seconds, "cache_hits": self.cache_hits,
                "turn_board_counts": {str(k): v for k, v in self.board_counts.items()} if counts else {},
                "turn_board_sample_draws": {str(k): v for k, v in self.sample_draw_counts.items()} if counts else {},
                "turn_distinct_boards": sum(v > 0 for v in counts),
                "turn_board_min_sweeps": min(counts) if counts else 0,
                "turn_board_mean_sweeps": float(np.mean(counts)) if counts else 0.,
                "turn_board_median_sweeps": float(np.median(counts)) if counts else 0.,
                "turn_boards_at_least_four_sweeps": sum(v >= 4 for v in counts),
                "coverage_unit": "completed frozen-profile update rounds containing this board",
                "chance_importance": 48/44 if self.street == 2 else 1.,
                "future_initialization": self.future_initialization,
                "stopped_reason": self.last_stop, "elapsed_seconds": time.monotonic() - self.started}


def verify_backend():
    """Small independent numerical preflight; no checkpoint or live holes used."""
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
    maximum, checks = 0., []
    reach = np.vstack((np.linspace(.2, 1.2, len(HANDS)), np.linspace(1.3, .3, len(HANDS))))
    for street in (2, 3):
        s = state(street)
        args = (s.get_game(), s, reach, BlueprintOracle(Prior(), 50000))
        solver = ParallelRangeSearch(*args, max_raises=1, threads=2, batch_size=2, average_delay=0)
        try:
            card = 34 if street == 2 else None
            packed = solver._pack(card)
            profile = {k: n.default for k, n in solver.nodes.items()}
            own = solver.kernels[solver.board].valid.astype(float)
            for player in (0, 1):
                expected = {}
                value = solver._walk(solver.root, player, own, solver.reach[1-player], profile,
                                     card, expected)
                actual, pending = solver._compiled_walk(packed, player, profile)
                maximum = max(maximum, float(np.max(np.abs(value-actual))))
                np.testing.assert_allclose(actual, value, atol=1e-11, rtol=1e-11)
                if set(pending) != set(expected):
                    raise AssertionError("Compiled information sets differ from reference")
                for key in expected:
                    for a, b in zip(pending[key], expected[key]):
                        maximum = max(maximum, float(np.max(np.abs(a-b))))
                        np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-11)
            checks.append(f"street_{street}_compiled_matches_numpy")
            if street == 2:
                _, parallel = solver._batch(cards=[34, 35])
                executor, solver._executor = solver._executor, None
                try:
                    _, serial = solver._batch(cards=[34, 35])
                finally:
                    solver._executor = executor
                for key in serial:
                    for a, b in zip(parallel[key], serial[key]):
                        np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-11)
                checks.append("frozen_parallel_batch_matches_serial_batch")
        finally:
            solver.close()
    return {"status": "VERIFIED", "checks": checks, "absolute_tolerance": 1e-11,
            "maximum_absolute_error": maximum}
