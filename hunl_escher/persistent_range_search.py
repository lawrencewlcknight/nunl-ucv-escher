"""Persistent native-action, full-range turn/river re-solving backend.

The caller supplies the *start of the betting round*, factored ranges there,
and immutable all-hand policies at its own earlier decisions. Public trees,
blueprint predictions and rank kernels survive a rebase; accumulated regrets
do not. Actions in this module are native OpenSpiel IDs, never menu indices.

This remains unsafe restricted-game re-solving. In particular neither a
river restricted-game certificate nor a response-based action admission test
is a full-HUNL exploitability guarantee.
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

from .modicum import HANDS, HAND_ARRAY, public_context, rebuild_public
from .range_search import HandKernel, RangeSearch, RangeSearchLimit, _Node
from .search_cfr import SearchBudgetExpired


_COMPILE_LOCK = threading.Lock()
_LIBRARY = None


def river_information_features(board, hands, kernel):
    """Exact v5 card and strategic channels for an entire river private range.

    The scalar encoder recomputes a board-only rank once per holding and scans
    all compatible opponents separately. Here one rank table and blocker-aware
    prefix contraction produce the identical descriptors. No learned feature
    approximation or hand bucketing is involved.
    """
    from . import strategic_features as strategic
    board = tuple(board)
    if len(board) != 5:
        raise ValueError("Vector river features require five public cards")
    hands = np.asarray(hands, dtype=np.int16)
    H = len(hands)
    hole_channel = np.zeros((H, 4, 13), dtype=np.float32)
    for column in (0, 1):
        hole_channel[np.arange(H), hands[:, column] % 4, hands[:, column] // 4] = 1.
    channels = [hole_channel]
    for cards in (board[:3], board[3:4], board[4:5]):
        channel = np.zeros((4, 13), dtype=np.float32)
        for card in cards:
            channel[card % 4, card // 4] = 1.
        channels.append(np.broadcast_to(channel, (H, 4, 13)))
    signatures = np.packbits(np.concatenate(channels, axis=2).astype(bool), axis=2, bitorder="big")
    numbers = (signatures.astype(np.uint64) << np.arange(48, -1, -8, dtype=np.uint64)).sum(axis=2)
    order = np.argsort(~numbers, axis=1, kind="stable")
    exact = np.concatenate([np.take_along_axis(channel, order[:, :, None], axis=1).reshape(H, 52)
                            for channel in channels], axis=1)
    values = np.zeros((H, len(strategic.CARD_NAMES)), dtype=np.float64)
    def put(name, value):
        values[:, strategic.CARD_NAMES.index(name)] = value
    hr = hands // 4 + 2
    hole_mask = np.bitwise_or(1 << (hr[:, 0] - 2), 1 << (hr[:, 1] - 2))
    put("hole_high_rank", hr.max(axis=1) / 14.)
    put("hole_low_rank", hr.min(axis=1) / 14.)
    put("pocket_pair", hr[:, 0] == hr[:, 1])
    put("hole_suited", hands[:, 0] % 4 == hands[:, 1] % 4)
    put("hole_rank_gap", np.abs(hr[:, 0] - hr[:, 1]) / 12.)
    put("hole_shared_straight_window", (hr[:, 0] != hr[:, 1]) & np.any(
        np.asarray([np.bitwise_and(hole_mask, window) == hole_mask for window in strategic._WINDOWS]), axis=0))
    put("hole_broadway_fraction", (hr >= 10).sum(axis=1) / 2.)
    ranks, categories, ties = strategic.rank_cards(np.column_stack((hands, np.tile(board, (H, 1)))))
    indices = np.flatnonzero(kernel.valid)
    if not np.array_equal(kernel.hands[indices], hands):
        raise ValueError("River feature domain differs from the rank kernel")
    groups, R = kernel.groups[indices], kernel.rank_count
    counts = np.bincount(groups, minlength=R)
    by_card = np.bincount(np.concatenate((hands[:, 0] * R + groups, hands[:, 1] * R + groups)),
                          minlength=52 * R).reshape(52, R)
    prefix = np.concatenate(([0], counts.cumsum()))
    card_prefix = np.concatenate((np.zeros((52, 1), dtype=np.int64), by_card.cumsum(axis=1)), axis=1)
    first, second = hands.T
    weaker = prefix[groups] - card_prefix[first, groups] - card_prefix[second, groups]
    equal = counts[groups] - by_card[first, groups] - by_card[second, groups] + 1
    mass = kernel.compatible_mass(kernel.valid.astype(float))[indices]
    stronger = mass - weaker - equal
    put("strength_available", 1.)
    put("current_win_fraction", weaker / mass)
    put("current_tie_fraction", equal / mass)
    put("current_loss_fraction", stronger / mass)
    put("current_pot_share", weaker / mass + equal / mass / 2.)
    put("currently_unbeatable", stronger == 0)
    put("currently_strict_nuts", weaker == mass)
    nuts = np.zeros(len(kernel.hands))
    nuts[indices] = groups == R - 1
    legal_nuts = kernel.compatible_mass(nuts)[indices]
    put("board_nuts_removed_fraction", 1. - legal_nuts / nuts.sum())
    put("board_nuts_legal_mass", legal_nuts / mass)
    for category, name in enumerate(strategic.CATEGORIES):
        put("made_" + name, categories == category)
    for column in range(5):
        put(f"made_tiebreak_{column}", ties[:, column] / 14.)
    br = np.asarray(board) // 4 + 2
    bc = np.bincount(br - 2, minlength=13)
    bs = np.bincount(np.asarray(board) % 4, minlength=4)
    board_mask = sum(1 << (int(rank) - 2) for rank in set(br))
    put("board_paired_rank_fraction", np.count_nonzero(bc >= 2) / 2.)
    put("board_max_multiplicity", bc.max() / 4.)
    put("board_max_suit_fraction", bs.max() / 5.)
    put("board_straight_window_fraction", max((board_mask & w).bit_count() for w in strategic._WINDOWS) / 5.)
    put("board_high_rank", br.max() / 14.)
    put("board_low_rank", br.min() / 14.)
    put("pocket_overpair", (hr[:, 0] == hr[:, 1]) & (hr[:, 0] > br.max()))
    put("hole_matches_board_top", (hr == br.max()).any(axis=1))
    put("hole_overcard_fraction", (hr > br.max()).sum(axis=1) / 2.)
    put("hole_matches_board_fraction", np.isin(hr, br).sum(axis=1) / 2.)
    board_rank, board_category, _ = strategic.rank_cards([board])
    put("river_board_category", board_category[0] / 8.)
    put("river_plays_board", ranks == board_rank[0])
    for suit in range(4):
        if bs[suit] >= 3:
            own = np.where(hands % 4 == suit, hr, 0)
            nut = max(rank for rank in range(2, 15) if (rank - 2) * 4 + suit not in board)
            put("board_flush_blocker_rank", own.max(axis=1) / 14.)
            put("nut_flush_blocker", (own == nut).any(axis=1))
    return exact, values.astype(np.float32)


def warmup_compiled_kernel():
    """Compile/load before starting a measured decision; no Python fallback.

    Sources are shipped with the Python package. A hash-addressed temporary
    cache is process-independent; unique outputs and atomic rename make worker
    startup safe. Building requires a C++17 compiler (g++ in the Batch image).
    """
    global _LIBRARY
    with _COMPILE_LOCK:
        if _LIBRARY is not None:
            return _LIBRARY
        source = Path(__file__).with_name("persistent_kernel.cpp")
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            raise RuntimeError("Persistent search requires a C++17 compiler; install g++")
        fingerprint = hashlib.sha256(source.read_bytes() + os.uname().machine.encode()
                                     + compiler.encode()).hexdigest()[:24]
        directory = Path(tempfile.gettempdir()) / "hunl-persistent-kernels"
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"kernel-{fingerprint}.so"
        if not target.exists():
            fd, temporary = tempfile.mkstemp(prefix="building-", suffix=".so", dir=directory)
            os.close(fd)
            try:
                subprocess.run([compiler, "-std=c++17", "-O3", "-DNDEBUG", "-fPIC", "-shared",
                                str(source), "-o", temporary], check=True, capture_output=True,
                               text=True, timeout=120)
                os.replace(temporary, target)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        library = ctypes.CDLL(str(target))
        # Pointer-valued ABI arguments are checked/prepared as contiguous arrays
        # by _compiled_walk, keeping this interface independent of NumPy ABI.
        library.hunl_persistent_walk.argtypes = ([ctypes.c_void_p] * 9
            + [ctypes.c_int] * 3 + [ctypes.c_double] * 2 + [ctypes.c_void_p] * 3)
        library.hunl_persistent_walk.restype = ctypes.c_int
        _LIBRARY = library
        return library


def warmup_compiled():
    """Worker-startup hook; compilation is outside the decision clock."""
    warmup_compiled_kernel()
    source = Path(__file__).with_name("persistent_kernel.cpp")
    return {"compiled_backend": "cpp17_full_range", "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "architecture": os.uname().machine, "compiler": shutil.which(os.environ.get("CXX", "c++")),
            "parallelism": "frozen-profile public-card C++ traversals via GIL-releasing ctypes"}


class PersistentRangeSearch(RangeSearch):
    """Richer public tree with reusable policies and cooperative CPU solving.

    ``required_actions`` maps public_context to native actions observed in play.
    These bypass the voluntary raise-depth cap, so an observed raise never gets
    silently mapped to a different size. ``extra_actions`` contains previously
    admitted public sizes; use :meth:`refine` to admit new response-tested sizes.
    ``policy_prior`` and ``fixed_policies`` contain (native IDs, HxA rows).
    """
    def __init__(self, game, public_state, reach, oracle, *, seed=0, max_raises=2,
                 max_nodes=32768, average_delay=16, deadline=None,
                 fixed_policies=None, policy_prior=None, shared_cache=None,
                 required_actions=None, extra_actions=None, threads=1,
                 warm_start_weight=15., max_table_bytes=2 * 1024**3,
                 future_max_raises=1):
        if type(threads) is not int or threads < 1:
            raise ValueError("threads must be a positive integer")
        if not np.isfinite(warm_start_weight) or warm_start_weight < 0:
            raise ValueError("warm_start_weight must be finite and nonnegative")
        if type(max_table_bytes) is not int or max_table_bytes < 1:
            raise ValueError("max_table_bytes must be a positive integer")
        if type(future_max_raises) is not int or future_max_raises < 0:
            raise ValueError("future_max_raises must be a nonnegative integer")
        self.library = warmup_compiled_kernel()
        self.threads, self.warm_start_weight = threads, float(warm_start_weight)
        self.max_table_bytes = max_table_bytes
        self.future_max_raises = future_max_raises
        self.shared_cache = {} if shared_cache is None else shared_cache
        self.shared_cache.setdefault("kernels", {})
        self.shared_cache.setdefault("blueprint", {})
        self.shared_cache.setdefault("neural_public_boards", {})
        self.policy_prior = {} if policy_prior is None else policy_prior
        self.required_actions = self._action_map(required_actions)
        self.extra_actions = self._action_map(extra_actions)
        self._table_bytes = 0
        self._packed = {}
        self.rebases = 0
        self.reused_policy_nodes = 0
        self.warm_start_status = "not_started"
        self.refinement_records = []
        self.public_samples = 0
        self.tree_preparation_seconds = 0.
        self.traversal_seconds = 0.
        self._root_state = None
        self._warm_started = False
        self._executor = ThreadPoolExecutor(max_workers=threads) if threads > 1 else None
        super().__init__(game, public_state, reach, oracle, seed=seed,
                         max_raises=max_raises, max_nodes=max_nodes,
                         average_delay=average_delay, deadline=deadline,
                         fixed_policies=fixed_policies, future_initialization="blueprint")
        # Share exactly the public kernels, never a live-hand-dependent key.
        self.shared_cache["kernels"].update(self.kernels)

    @staticmethod
    def _action_map(values):
        result = {}
        for context, actions in ({} if values is None else values).items():
            if any(type(action) is not int or action < 0 for action in actions):
                raise ValueError("Public action maps require native nonnegative integers")
            result[context] = tuple(sorted(set(actions)))
        return result

    def close(self):
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def _kernel(self, board):
        board = tuple(board)
        if board not in self.kernels:
            cached = self.shared_cache["kernels"].get(board)
            if cached is None:
                self._check()
                cached = HandKernel(board)
                self.shared_cache["kernels"][board] = cached
            self.kernels[board] = cached
        self._check()
        return self.kernels[board]

    @staticmethod
    def _project(actions, source_actions, source_rows):
        source_rows = np.asarray(source_rows, dtype=np.float64)
        source_actions = tuple(source_actions)
        if source_rows.shape != (len(HANDS), len(source_actions)):
            raise ValueError("A public strategy has incorrect global hand shape")
        if not np.isfinite(source_rows).all() or (source_rows < 0).any():
            raise ValueError("A public strategy contains invalid probabilities")
        rows = np.zeros((len(HANDS), len(actions)), dtype=np.float64)
        for column, action in enumerate(actions):
            if action in source_actions:
                rows[:, column] = source_rows[:, source_actions.index(action)]
        return rows

    def _blueprint(self, view):
        context = public_context(view)
        cached = self.shared_cache["blueprint"].get(context)
        if cached is not None:
            return cached
        actions = tuple(int(action) for action in view.native_actions if action is not None)
        rows = np.zeros((len(HANDS), len(actions)), dtype=np.float64)
        indices = np.flatnonzero(self._kernel(view.board_cards).valid)
        fast = self._factored_blueprint(view, indices)
        if fast is not None:
            for column, native in enumerate(actions):
                rows[indices, column] = fast[:, view.native_actions.index(native)]
            self._check()
            self.shared_cache["blueprint"][context] = (actions, rows)
            return actions, rows
        for start in range(0, len(indices), 256):
            self._check()
            subset = indices[start:start + 256]
            predictions = self.oracle.many([replace(view, hole_cards=HANDS[i]) for i in subset])
            for i, prediction in zip(subset, predictions):
                for menu, probability in prediction.items():
                    native = view.native_actions[menu]
                    if native is not None:
                        rows[i, actions.index(native)] += probability
        self._check()
        self.shared_cache["blueprint"][context] = (actions, rows)
        return actions, rows

    def _factored_blueprint(self, view, indices):
        """Exact frozen-v5 inference with board/hand branch reuse.

        This is an algebraic factoring of StructuredHUNLMLP, not a distilled or
        abstracted policy. Cards and strategic features do not depend on public
        bets. Public context is common to the range, except three explicit
        own-strength economics interactions, which are filled vectorially.
        Unsupported encoders/models take the general oracle path.
        """
        from .features import HUNLFeatureEncoder, StructuredHUNLMLP
        blueprint = getattr(self.oracle, "blueprint", None)
        encoder = getattr(blueprint, "feature_encoder", None)
        model = getattr(blueprint, "model", None)
        from . import strategic_features as strategic_module
        if (type(encoder) is not HUNLFeatureEncoder or type(model) is not StructuredHUNLMLP
                or encoder.encoder_id != "hunl_strategic_public_state_v5"
                or encoder.card_module is not strategic_module
                or model.layout.card_size != 208
                or model.layout.strategic_size != len(strategic_module.CARD_NAMES)):
            return None
        torch = blueprint._torch
        cache = self.shared_cache["neural_public_boards"]
        key = (id(model), tuple(view.board_cards))
        cached = cache.get(key)
        if cached is None:
            # Complete authentic encoder rows once per board. Using the
            # original encoder keeps suit canonicalization and card features
            # identical to the checkpoint contract.
            split = model.layout.card_size
            if len(view.board_cards) == 5:
                cards, own = river_information_features(view.board_cards, HAND_ARRAY[indices],
                                                        self._kernel(view.board_cards))
            else:
                rows = []
                for start in range(0, len(indices), 256):
                    self._check()
                    rows.extend(encoder.encode_decision(replace(view, hole_cards=HANDS[i]))
                                for i in indices[start:start + 256])
                features = np.asarray(rows, dtype=np.float32)
                cards = features[:, :split]
                own = features[:, split:split + model.layout.strategic_size].copy()
            with torch.inference_mode():
                card_branch = model.card_encoder(torch.as_tensor(cards))
                strategic_branch = model.strategic_encoder(torch.as_tensor(own))
            cached = (own, card_branch, strategic_branch)
            cache[key] = cached
        own, card_branch, strategic_branch = cached
        strategic = encoder.card_module
        economics = np.tile(strategic.betting_features(view, own[0]), (len(indices), 1))
        cost = min(view.to_call, view.stacks[view.actor])
        called_pot = view.pot + cost
        effective = min(view.stacks[view.actor] - cost, view.stacks[1-view.actor])
        strength = own[:, strategic.CARD_NAMES.index("current_pot_share")].astype(np.float64)
        available = own[:, strategic.CARD_NAMES.index("strength_available")] != 0
        available &= view.player == view.actor
        economics[:, 8] = np.where(available, strength - cost / called_pot, 0.)
        economics[:, 9] = np.where(available, strength * cost / max(view.stacks[view.actor], 1), 0.)
        economics[:, 10] = np.where(available, strength * effective / (called_pot + effective), 0.)
        # Only turn/river views enter this backend; preflop equity interactions
        # are exactly zero in the original encoder on these streets.
        economics[:, 11:14] = 0.
        context = np.concatenate((np.tile(encoder._context(view), (len(indices), 1)),
                                  economics), axis=1).astype(np.float32)
        self._check()
        with torch.inference_mode():
            context_branch = model.context_encoder(torch.as_tensor(context))
            joined = torch.cat((card_branch, context_branch, strategic_branch), dim=-1)
            logits = model.output(model.trunk(joined))
            mask = torch.as_tensor(view.legal_mask, dtype=torch.bool)
            probabilities = torch.softmax(logits.masked_fill(~mask, -1e21), dim=-1).cpu().numpy()
        probabilities = probabilities.astype(np.float64)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        self.oracle.rows += len(indices)
        return probabilities

    def _default(self, view, actions):
        mask = self._kernel(view.board_cards).valid
        context = public_context(view)
        if context in self.fixed_policies:
            rows = self._project(actions, *self.fixed_policies[context])
        else:
            blueprint = self._project(actions, *self._blueprint(view))
            rows = blueprint
            if context in self.policy_prior:
                previous = self._project(actions, *self.policy_prior[context])
                masses = previous.sum(axis=1)
                rows = np.where((masses > 0)[:, None], previous, blueprint)
                self.reused_policy_nodes += 1
        masses = rows.sum(axis=1)
        if (masses[mask] <= 0).any():
            raise RangeSearchLimit("Initial policy has zero mass in the native betting tree")
        rows /= np.where(masses > 0, masses, 1.)[:, None]
        rows[~mask] = 0
        return rows

    def _build(self, state, raises, folder=None):
        self._check()
        if self.node_count >= self.max_nodes:
            raise RangeSearchLimit(f"Terminal tree exceeds max_nodes={self.max_nodes}")
        self.node_count += 1
        board = tuple(state._cards[4:])
        if state.is_terminal():
            if folder is None and len(board) != 5:
                raise RangeSearchLimit("A non-fold terminal lacks a complete board")
            return _Node("terminal", None, board, folder=folder, spent=state._spent(),
                         history=tuple(state._public_history))
        if state.is_chance_node():
            if self.street != 2 or len(board) != 4:
                raise RangeSearchLimit("Only turn-to-river public chance is supported")
            return _Node("chance", state, board)
        view = state.decision_view()
        context = public_context(view)
        required = set(self.required_actions.get(context, ()))
        if context in self.fixed_policies:
            fixed_actions, fixed_rows = self.fixed_policies[context]
            required.update(a for a, mass in zip(fixed_actions, np.asarray(fixed_rows).sum(axis=0))
                            if mass > 0)
        candidates = set(a for a in view.native_actions if a is not None)
        candidates.update(required)
        candidates.update(self.extra_actions.get(context, ()))
        fold, call, minimum, maximum = state._bounds()
        raise_cap = self.future_max_raises if view.street > self.street else self.max_raises
        actions = tuple(sorted(a for a in candidates
            if ((a == 0 and fold) or (a == 1 and call)
                or (minimum is not None and minimum <= a <= maximum
                    and (raises < raise_cap or a in required)))))
        if not actions:
            raise RangeSearchLimit("A native betting node has no actions")
        required_bytes = 3 * len(HANDS) * len(actions) * 8
        if self._table_bytes + required_bytes > self.max_table_bytes:
            raise RangeSearchLimit("Persistent strategy tables exceed max_table_bytes")
        default = self._default(view, actions)
        node = _Node("decision", state, board, player=view.actor, actions=actions,
                     context=context, history=tuple(state._public_history), default=default,
                     fixed=context in self.fixed_policies)
        node.raises = raises
        node.regrets = np.zeros_like(default)
        node.strategy_sum = np.zeros_like(default)
        self._table_bytes += required_bytes
        self.nodes[context] = node
        if self._root_state is None:
            self._root_state = state.clone()
        for action in actions:
            child = state.clone()
            child.apply_native_action(action)
            node.children[action] = self._build(child, raises + (action >= 2),
                                               view.actor if action == 0 else None)
        return node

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

    def _pack(self, card, root=None):
        root = self.root if root is None else root
        cache_key = (card, id(root))
        if cache_key in self._packed:
            return self._packed[cache_key]
        self._prepare(root, card)
        nodes, children, slots, boards = [], [], [], []
        offset = 0
        def visit(node):
            nonlocal offset
            self._check()
            board = (*node.board, card) if node.kind == "chance" else node.board
            if board not in boards:
                boards.append(board)
            kernel_index = boards.index(board)
            index = len(nodes)
            nodes.append(None)
            if node.kind == "terminal":
                nodes[index] = [0, -1 if node.folder is None else node.folder, kernel_index,
                                0, 0, 0, *node.spent]
                return index
            next_nodes = ([node.children[card]] if node.kind == "chance"
                          else [node.children[action] for action in node.actions])
            start = len(children)
            children.extend([0] * len(next_nodes))
            slot = offset
            if node.kind == "decision":
                offset += len(HANDS) * len(node.actions)
                slots.append((node, slot))
            nodes[index] = [2 if node.kind == "chance" else (3 if node.fixed else 1),
                            node.player, kernel_index, start, len(next_nodes), slot, 0, 0]
            for i, child in enumerate(next_nodes):
                children[start + i] = visit(child)
            return index
        visit(root)
        kernels = [self._kernel(board) for board in boards]
        result = {
            "nodes": np.asarray(nodes, dtype=np.int64),
            "children": np.asarray(children, dtype=np.int32),
            "cards": np.asarray(HAND_ARRAY, dtype=np.int32),
            "groups": np.asarray([kernel.groups if kernel.groups is not None
                                  else np.zeros(len(HANDS)) for kernel in kernels], dtype=np.int32),
            "ranks": np.asarray([kernel.rank_count for kernel in kernels], dtype=np.int32),
            "valid": np.asarray([kernel.valid for kernel in kernels], dtype=np.uint8),
            "slots": slots, "size": offset,
        }
        self._packed[cache_key] = result
        return result

    def _compiled_walk(self, packed, player, profile, *, own=None, opponent=None,
                       best_response=False, importance=None, deadline=None):
        sigma = np.empty(packed["size"], dtype=np.float64)
        for node, offset in packed["slots"]:
            rows = profile.get(node.context)
            if rows is None:
                rows = self._matching(node)
            sigma[offset:offset + node.default.size] = rows.ravel()
        valid = self._kernel(self.board).valid.astype(np.float64)
        own = np.ascontiguousarray(valid if own is None else own, dtype=np.float64)
        opponent = np.ascontiguousarray(self.reach[1-player] if opponent is None else opponent,
                                        dtype=np.float64)
        delta, average = np.zeros_like(sigma), np.zeros_like(sigma)
        values = np.empty(len(HANDS), dtype=np.float64)
        deadline = self.deadline if deadline is None else deadline
        seconds = max(0., deadline - time.monotonic()) if deadline is not None else 86400.
        arrays = [packed[name] for name in ("nodes", "children", "cards", "groups", "ranks", "valid")]
        arrays.extend((sigma, own, opponent))
        result = self.library.hunl_persistent_walk(
            *(array.ctypes.data for array in arrays), len(HANDS), player, int(best_response),
            (48/44 if self.street == 2 else 1.) if importance is None else importance, seconds,
            delta.ctypes.data, average.ctypes.data, values.ctypes.data)
        if result == 1:
            raise SearchBudgetExpired()
        if result:
            raise RuntimeError("Compiled public-tree traversal failed")
        if not (np.isfinite(delta).all() and np.isfinite(average).all() and np.isfinite(values).all()):
            raise FloatingPointError("Nonfinite compiled public-tree traversal")
        pending = {node.context: (delta[offset:offset + node.default.size].reshape(node.default.shape),
                                 average[offset:offset + node.default.size].reshape(node.default.shape))
                   for node, offset in packed["slots"] if node.player == player}
        return values, pending

    def _pair(self, packed, profile, *, warm=False):
        # Exact river best-response warm starts respect all fixed commitments.
        # Turn warm starts evaluate the prior, never peek at a sampled river to
        # choose a pre-river best response (that would be clairvoyant).
        first_value, first = self._compiled_walk(packed, 0, profile,
                                                best_response=warm and self.street == 3)
        second_profile = profile
        if self.street == 3 and not warm:
            second_profile = dict(profile)
            for key, (delta, _) in first.items():
                node = self.nodes[key]
                second_profile[key] = self._matching(node, np.maximum(node.regrets + delta, 0))
        second_value, second = self._compiled_walk(packed, 1, second_profile,
                                                  best_response=warm and self.street == 3)
        return (first_value, second_value), {**first, **second}

    def _batch(self, count, *, warm=False):
        started = time.monotonic()
        cards = ([int(self.rng.choice(tuple(self.board_counts))) for _ in range(count)]
                 if self.street == 2 else [None])
        try:
            packed = [self._pack(card) for card in cards]
        finally:
            self.tree_preparation_seconds += time.monotonic() - started
        # All tree and neural initialization is serial. Worker threads only
        # read immutable arrays and run C++ (which releases the Python GIL).
        profile = {node.context: (node.default if warm else self._matching(node))
                   for item in packed for node, _ in item["slots"]}
        started = time.monotonic()
        if self._executor is None or len(packed) == 1:
            results = [self._pair(item, profile, warm=warm) for item in packed]
        else:
            futures = [self._executor.submit(self._pair, item, profile, warm=warm) for item in packed]
            results, failure = [], None
            for future in futures:
                try:
                    results.append(future.result())
                except BaseException as exc:
                    failure = exc
            if failure is not None:
                raise failure
        self._check()
        self.traversal_seconds += time.monotonic() - started
        updates = {}
        for _, pending in results:
            for key, (delta, average) in pending.items():
                if key not in updates:
                    updates[key] = (delta.copy() / len(cards), average.copy() / len(cards))
                else:
                    updates[key][0][:] += delta / len(cards)
                    updates[key][1][:] += average / len(cards)
        return cards, updates

    def warm_start(self, deadline=None):
        """Atomic prior-policy pseudo-iterations; do not count as real coverage.

        River regrets use exact best-response continuation action values, as in
        a strategy warm start. Turn uses unbiased sampled on-policy advantages
        instead, because a per-sampled-card best response would see the future.
        """
        if deadline is not None:
            self.deadline = deadline
        if self._warm_started or self.warm_start_weight == 0:
            return self.diagnostics()
        rng = copy.deepcopy(self.rng.bit_generator.state)
        try:
            _, updates = self._batch(self.threads if self.street == 2 else 1, warm=True)
        except (SearchBudgetExpired, RangeSearchLimit):
            self.rng.bit_generator.state = rng
            self.warm_start_status = "budget_rejected"
            return self.diagnostics()
        for key, (delta, average) in updates.items():
            node = self.nodes[key]
            if not node.fixed:
                seeded = self.warm_start_weight * delta
                node.regrets[:] = np.maximum(seeded, 0) if self.street == 3 else seeded
            node.strategy_sum[:] = self.warm_start_weight * average
        self._warm_started = True
        self.warm_start_status = ("river_best_response" if self.street == 3
                                  else "turn_sampled_policy_advantages")
        return self.diagnostics()

    def advance(self, iterations, deadline=None):
        if type(iterations) is not int or iterations < 0:
            raise ValueError("iterations must be a nonnegative integer")
        if deadline is not None:
            self.deadline = deadline
        consumed = 0
        self.last_stop = "iteration_budget"
        while consumed < iterations:
            count = min(self.threads if self.street == 2 else 1, iterations - consumed)
            rng = copy.deepcopy(self.rng.bit_generator.state)
            try:
                cards, updates = self._batch(count)
            except (SearchBudgetExpired, RangeSearchLimit, FloatingPointError) as exc:
                self.rng.bit_generator.state = rng
                self.last_stop = ("deadline" if isinstance(exc, SearchBudgetExpired) else
                                  "structural_limit" if isinstance(exc, RangeSearchLimit) else
                                  "nonfinite_update")
                break
            t = self.iterations + len(cards)
            for key, (delta, average) in updates.items():
                node = self.nodes[key]
                if not node.fixed:
                    if self.street == 3:
                        node.regrets[:] = np.maximum(node.regrets + delta, 0)
                    else:
                        node.regrets += t * delta
                weight = max(0, t - self.average_delay)
                if weight:
                    node.strategy_sum += weight * average
                    node.average_sweeps += len(cards) if self.street == 3 or len(node.board) == 4 else sum(
                        card == node.board[-1] for card in cards)
                node.sweeps += len(cards) if self.street == 3 or len(node.board) == 4 else sum(
                    card == node.board[-1] for card in cards)
            self.iterations = t
            self.public_samples += len(cards)
            for card in cards:
                if card is not None:
                    self.board_counts[card] += 1
            consumed += len(cards)
        return self.diagnostics()

    def policy_at(self, context):
        node = self.nodes.get(context)
        if node is None:
            raise KeyError("Public decision is not represented in this tree")
        return node.actions, self._average(node).copy()

    def policies(self):
        return {key: (node.actions, self._average(node).copy()) for key, node in self.nodes.items()
                if node.average_sweeps or self._warm_started}

    def river_certificate(self, deadline=None):
        """Exact restricted-game certificate respecting fixed past actions.

        The reference is P368 at free nodes, not the exported/warm-start prior.
        Fixed earlier own strategies are part of BOTH constrained games.
        """
        if self.street != 3:
            raise ValueError("An exact river certificate requires a river root")
        started, old_deadline = time.monotonic(), self.deadline
        if deadline is not None:
            self.deadline = deadline
        try:
            packed = self._pack(None)
            reference = {}
            for key, node in self.nodes.items():
                if node.fixed:
                    reference[key] = node.default
                else:
                    rows = self._project(node.actions, *self._blueprint(node.state.decision_view()))
                    masses = rows.sum(axis=1)
                    valid = self.kernels[node.board].valid
                    if (masses[valid] <= 0).any():
                        raise RangeSearchLimit("Blueprint has no support in the constrained river game")
                    reference[key] = np.divide(rows, masses[:, None], out=np.zeros_like(rows),
                                               where=masses[:, None] > 0)
            result = {}
            for name, profile in (("search", {key: self._average(node) for key, node in self.nodes.items()}),
                                  ("blueprint", reference)):
                value, _ = self._compiled_walk(packed, 0, profile)
                expected = float(self.reach[0] @ value / self.joint_mass)
                best = []
                for player in (0, 1):
                    values, _ = self._compiled_walk(packed, player, profile, best_response=True)
                    best.append(float(self.reach[player] @ values / self.joint_mass))
                if sum(best) < -1e-8:
                    raise FloatingPointError("Negative restricted-game NashConv")
                result[f"{name}_expected_p0_bb"] = expected
                result[f"{name}_best_response_values_bb"] = best
                result[f"{name}_nash_conv_bb"] = max(0., sum(best))
            self._check()
        except SearchBudgetExpired:
            return None
        finally:
            self.deadline = old_deadline
        result.update({"status": "complete", "scope": "exact native restricted river game with immutable past commitments",
                       "blueprint_reference": "frozen neural blueprint at free nodes; committed past own policies fixed",
                       "root_private_hands": int(self.kernels[self.board].valid.sum()),
                       "compatible_joint_mass": self.joint_mass,
                       "nash_conv_change_bb": result["search_nash_conv_bb"] - result["blueprint_nash_conv_bb"],
                       "elapsed_seconds": time.monotonic() - started})
        return result

    def rebase(self, reach, fixed_policies, *, deadline=None, policy_prior=None,
               required_actions=None):
        """Reset statistical state after conditioning; preserve public work.

        Changed commitments/reaches define a different restricted game. Old
        average strategies seed the new game but old regrets are never reused.
        A genuinely new observed action rebuilds topology using cached public
        kernels and blueprint predictions, with rollback on a failed rebuild.
        """
        if deadline is not None:
            self.deadline = deadline
        new_reach = np.asarray(reach, dtype=np.float64).copy()
        if new_reach.shape != (2, len(HANDS)) or not np.isfinite(new_reach).all() or (new_reach < 0).any():
            raise ValueError("Invalid rebase ranges")
        new_reach *= self._kernel(self.board).valid
        mass = new_reach.sum(axis=1)
        if (mass <= 0).any():
            raise ValueError("Rebase range has no board-compatible mass")
        new_reach /= mass[:, None]
        joint = float(new_reach[0] @ self.kernels[self.board].compatible_mass(new_reach[1]))
        if joint <= 0:
            raise ValueError("Rebase ranges have no compatible deals")
        prior = self.policies() if policy_prior is None else policy_prior
        required = self.required_actions if required_actions is None else self._action_map(required_actions)
        changed_tree = any(not set(actions).issubset(self.nodes[key].actions if key in self.nodes else ())
                           for key, actions in required.items())
        old = (self.fixed_policies, self.policy_prior, self.required_actions,
               self.nodes, self.root, self.node_count, self._table_bytes)
        self.fixed_policies, self.policy_prior, self.required_actions = fixed_policies, prior, required
        if changed_tree:
            self.nodes, self.node_count, self._table_bytes = {}, 0, 0
            try:
                root = self._build(self._root_state.clone(), raises=0)
            except BaseException:
                (self.fixed_policies, self.policy_prior, self.required_actions, self.nodes,
                 self.root, self.node_count, self._table_bytes) = old
                raise
            self.root = root
        else:
            # Prepare all defaults before touching a live table, so deadline
            # failures cannot half-apply new all-hand commitments.
            try:
                defaults = {key: self._default(node.state.decision_view(), node.actions)
                            for key, node in self.nodes.items()}
            except BaseException:
                self.fixed_policies, self.policy_prior, self.required_actions = old[:3]
                raise
            for key, node in self.nodes.items():
                node.default = defaults[key]
                node.fixed = key in fixed_policies
                node.regrets.fill(0)
                node.strategy_sum.fill(0)
                node.sweeps = node.average_sweeps = 0
        self.reach, self.joint_mass = new_reach, joint
        self.actions, self.root_context = self.root.actions, self.root.context
        self._packed.clear()
        self.iterations, self.public_samples = 0, 0
        self.board_counts = {card: 0 for card in range(52) if card not in self.board}
        self._warm_started = False
        self.warm_start_status = "not_started"
        self.rebases += 1
        return self.diagnostics()

    def _conditioned_reaches(self, target, profile):
        """Ranges at one public node, accounting for every intervening action."""
        def walk(node, ranges):
            if node is target:
                return ranges
            if node.kind == "decision":
                sigma = profile[node.context]
                for column, child in enumerate(node.children.values()):
                    updated = ranges.copy()
                    updated[node.player] *= sigma[:, column]
                    result = walk(child, updated)
                    if result is not None:
                        return result
            elif node.kind == "chance":
                for child in node.children.values():
                    result = walk(child, ranges * self._kernel(child.board).valid)
                    if result is not None:
                        return result
            return None
        result = walk(self.root, self.reach.copy())
        if result is None:
            raise KeyError("Refinement target is unreachable in the public tree")
        return result

    def refine(self, context, candidates, *, threshold_bb=.02, deadline=None):
        """Admit native actions with positive range-weighted response value.

        This budgeted one-step policy-improvement test evaluates each candidate
        with its blueprint continuation against the frozen incumbent profile.
        It uses every compatible holding. Turn estimates use the SAME sampled
        public card for candidate/incumbent and are labeled estimates; admission
        is not a convergence or safety certificate. Re-solving follows admission.
        """
        if not np.isfinite(threshold_bb) or threshold_bb < 0:
            raise ValueError("threshold_bb must be nonnegative and finite")
        if deadline is not None:
            self.deadline = deadline
        node = self.nodes[context]
        if node.fixed:
            return {"status": "fixed_commitment", "admitted": []}
        if len(node.board) == 4:
            # One public sample plus a positive-part selection is optimistic:
            # it is not evidence of a profitable pre-river action. The exact
            # response admission is deliberately river-only until a held-out
            # public-card confidence procedure is supplied.
            return {"status": "turn_admission_requires_validated_chance_estimate", "admitted": []}
        rng = copy.deepcopy(self.rng.bit_generator.state)
        profile = {key: self._average(item) for key, item in self.nodes.items()}
        reach = self._conditioned_reaches(node, profile)
        kernel = self._kernel(node.board)
        joint = float(reach[0] @ kernel.compatible_mass(reach[1]))
        if joint <= 0:
            return {"status": "zero_public_reach", "admitted": []}
        player = node.player
        card = int(self.rng.choice(tuple(self.board_counts))) if len(node.board) == 4 else None
        records, admitted = [], []
        try:
            incumbent, _ = self._compiled_walk(self._pack(card, node), player, profile,
                                               opponent=reach[1-player])
            for action in sorted(set(candidates)):
                self._check()
                if type(action) is not int or action in node.actions:
                    continue
                child_state = node.state.clone()
                child_state.apply_native_action(action)
                old_keys, old_count, old_bytes = set(self.nodes), self.node_count, self._table_bytes
                try:
                    child = self._build(child_state, node.raises + (action >= 2),
                                        player if action == 0 else None)
                    candidate_value, _ = self._compiled_walk(self._pack(card, child), player, profile,
                                                             opponent=reach[1-player])
                    # A local deviation may be selected independently for each
                    # OWN holding; no opponent cards are exposed to the choice.
                    gain = float(reach[player] @ np.maximum(candidate_value - incumbent, 0) / joint)
                    accepted = gain > threshold_bb
                    records.append({"native_action": action, "positive_deviation_bb": gain,
                                    "accepted": accepted})
                    if accepted:
                        if self._table_bytes + 3 * len(HANDS) * 8 * (len(admitted) + 1) > self.max_table_bytes:
                            raise RangeSearchLimit("Refinement exceeds max_table_bytes")
                        admitted.append((action, child))
                    else:
                        for key in set(self.nodes) - old_keys:
                            del self.nodes[key]
                        self.node_count, self._table_bytes = old_count, old_bytes
                except BaseException:
                    for key in set(self.nodes) - old_keys:
                        del self.nodes[key]
                    self.node_count, self._table_bytes = old_count, old_bytes
                    raise
        except (SearchBudgetExpired, RangeSearchLimit):
            # Completed admissions are valid; unfinished candidate table work
            # was rolled back above. A timeout never creates a fake leaf value.
            self.rng.bit_generator.state = rng
        finally:
            # Candidate packs own references to rejected trees. Do not let
            # these temporary response tests retain hidden strategy tables.
            self._packed.clear()
        if admitted:
            prior = self.policies()
            old_actions = node.actions
            mapping = dict(node.children)
            mapping.update(admitted)
            node.actions = tuple(sorted(mapping))
            node.children = {action: mapping[action] for action in node.actions}
            self.extra_actions[context] = tuple(sorted(set(self.extra_actions.get(context, ()))
                                                        | {a for a, _ in admitted}))
            extra_bytes = 3 * len(HANDS) * (len(node.actions) - len(old_actions)) * 8
            self._table_bytes += extra_bytes
            node.default = self._project(node.actions, *prior.get(context, (old_actions, node.default)))
            node.regrets = np.zeros_like(node.default)
            node.strategy_sum = np.zeros_like(node.default)
            self._packed.clear()
            # The game changed. Retain priors but reset ALL cumulative regrets.
            for key, item in self.nodes.items():
                if key in prior and not item.fixed:
                    item.default = self._project(item.actions, *prior[key])
                item.regrets.fill(0)
                item.strategy_sum.fill(0)
                item.sweeps = item.average_sweeps = 0
            self.iterations, self.public_samples = 0, 0
            self.board_counts = {c: 0 for c in self.board_counts}
            self._warm_started = False
            self.actions = self.root.actions
        record = {"status": "complete" if records else "no_completed_candidates",
                  "admitted": [a for a, _ in admitted], "candidates": records,
                  "estimator": "exact_river" if card is None else "paired_sampled_turn",
                  "threshold_bb": threshold_bb}
        self.refinement_records.append(record)
        return record

    def diagnostics(self):
        # Diagnostics must remain available after deadline expiry.
        memory = sum(node.default.nbytes + node.regrets.nbytes + node.strategy_sum.nbytes
                     for node in self.nodes.values())
        counts = list(self.board_counts.values()) if self.street == 2 else []
        valid = self.kernels[self.board].valid
        return {"solver": "persistent_native_cfr_plus" if self.street == 3 else
                          "persistent_native_minibatch_linear_cfr",
                "compiled_backend": "cpp17_full_range", "threads_per_decision": self.threads,
                "iterations": self.iterations, "public_samples": self.public_samples,
                "tree_preparation_seconds": self.tree_preparation_seconds,
                "traversal_seconds": self.traversal_seconds,
                "root_sweeps": self.root.sweeps, "root_average_sweeps": self.root.average_sweeps,
                "root_private_hands": int(valid.sum()),
                "root_hand_updates": self.root.sweeps * int(valid.sum()),
                "decision_nodes": len(self.nodes), "tree_nodes": self.node_count,
                "table_bytes": memory, "max_table_bytes": self.max_table_bytes,
                "average_delay": self.average_delay, "rebases": self.rebases,
                "current_max_raises": self.max_raises, "future_max_raises": self.future_max_raises,
                "warm_start_status": self.warm_start_status,
                "warm_start_weight": self.warm_start_weight,
                "reused_policy_nodes": self.reused_policy_nodes,
                "turn_board_counts": {str(k): v for k, v in self.board_counts.items()} if counts else {},
                "turn_distinct_boards": sum(value > 0 for value in counts),
                "turn_board_min_sweeps": min(counts) if counts else 0,
                "turn_board_mean_sweeps": float(np.mean(counts)) if counts else 0.,
                "turn_board_median_sweeps": float(np.median(counts)) if counts else 0.,
                "turn_boards_at_least_four_sweeps": sum(value >= 4 for value in counts),
                "chance_importance": 48/44 if self.street == 2 else 1.,
                "future_initialization": "blueprint", "actions_are_native": True,
                "action_refinements": self.refinement_records,
                "stopped_reason": self.last_stop, "elapsed_seconds": time.monotonic() - self.started}
