"""Process-parallel continuation simulation with centrally batched inference.

Workers receive hypothetical cards and public histories, never a blueprint.
They return the acting player's DecisionView and its exact encoded features;
the parent batches ready requests asynchronously through the frozen network.
Two randomized antipodal turn strata preserve the uniform conditional chance
law. They are correlated draws, not two independent MCCFR updates. A complete
independent pair is the unit used for uncertainty estimates.

Pools belong to the match process, survive policy/hand changes, and must be
shut down by that process's finally block. On Linux parent death also kills
workers, including when the match is stopped by an outer hard watchdog.
"""
from __future__ import annotations

import atexit
from collections import deque, OrderedDict
import ctypes
import hashlib
import math
import multiprocessing as mp
from multiprocessing.connection import wait
import os
import random
import signal
import sys
import time

import numpy as np

from .search_cfr import SearchBudgetExpired


def _check(deadline):
    if time.monotonic() >= deadline:
        raise SearchBudgetExpired("parallel continuation deadline")


def _integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


def _seed(identity):
    return int.from_bytes(hashlib.blake2b(repr(identity).encode(), digest_size=8).digest(), "little")


def stratified_turn_pair(remaining, offset):
    """Exact uniform marginals for a uniform integer offset in [0, 2*n).

    The two half-circle strata never choose the same card. This also works for
    an odd number of remaining cards (45 at a blocker-valid flop boundary).
    No importance correction is needed: each marginal is exactly uniform.
    """
    remaining = tuple(remaining)
    n = len(remaining)
    if n < 2 or len(set(remaining)) != n:
        raise ValueError("At least two distinct remaining cards are required")
    _integer(offset, "offset", 0, 2 * n - 1)
    return remaining[offset // 2], remaining[((offset + n) % (2 * n)) // 2]


def rollout_randomness(cards, *, seed, nonce, sample, boundary, repetitions,
                       stratified_turns=True, audit=False):
    """Deterministic decks/action seeds, shared by every continuation choice.

    Audit appends one independent estimator unit and cannot change the primary
    draws. Without stratification the streams exactly match BatchedContinuations.
    Conditional on each selected turn, the rest of the deck is uniform.
    """
    cards = tuple(map(int, cards))
    if len(cards) != 7 or len(set(cards)) != 7 or any(not 0 <= c < 52 for c in cards):
        raise ValueError("Expected four distinct private cards and three flop cards")
    _integer(repetitions, "repetitions", 1, 64)
    if stratified_turns and repetitions % 2:
        raise ValueError("Stratified continuations require an even repetition count")
    remaining = tuple(c for c in range(52) if c not in cards)
    identity = seed, nonce, sample, boundary, cards
    width = 2 if stratified_turns else 1
    blocks = np.random.SeedSequence(_seed(identity)).spawn(repetitions // width + int(audit))
    result = []
    for block in blocks:
        if stratified_turns:
            offset_stream, first, second = block.spawn(3)
            offset = random.Random(int(offset_stream.generate_state(1, dtype=np.uint64)[0])).randrange(2 * len(remaining))
            turns = stratified_turn_pair(remaining, offset)
            children = (first, second)
        else:
            turns, children = (None,), (block,)
        for turn, child in zip(turns, children):
            streams = child.spawn(3)
            deck_rng = np.random.default_rng(streams[0])
            tail = remaining if turn is None else tuple(c for c in remaining if c != turn)
            deck = tuple(map(int, deck_rng.permutation(tail)))
            if turn is not None:
                deck = (turn, *deck)
            action_seeds = tuple(int(s.generate_state(1, dtype=np.uint64)[0]) for s in streams[1:])
            result.append((deck, action_seeds))
    return result


def _parent_death_guard(expected_parent):
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
            raise OSError(ctypes.get_errno(), "Cannot establish parent-death guard")
        # Parent could have died between spawn and prctl.
        if os.getppid() != expected_parent:
            os.kill(os.getpid(), signal.SIGKILL)


def _rebuild(game, cards, history, path):
    state = game.new_initial_state()
    cursor = 0
    for code in history:
        if code == 0:
            if cursor >= len(cards):
                raise ValueError("Public history requests an unobserved card")
            state.apply_native_action(cards[cursor])
            cursor += 1
        elif code == -1:
            state.apply_native_action(0)
        elif code == -.5:
            state.apply_native_action(1)
        elif code > 0:
            state.apply_native_action(round(code * 20000))
        else:
            raise ValueError("Invalid public action")
    if cursor != 7:
        raise ValueError("Expected an observed flop root")
    for action in path:
        state.apply_action(action)
    if not state.is_chance_node() or len(state._cards) != 7:
        raise ValueError("Continuation must begin at the public turn chance node")
    return state


def _draw_action(view, policy, choice, rng):
    if choice not in range(4):
        raise ValueError("Unknown continuation choice")
    biased = {}
    for action, probability in policy.items():
        if (isinstance(action, bool) or not isinstance(action, (int, np.integer))
                or not 0 <= action < len(view.legal_mask) or not view.legal_mask[action]
                or not math.isfinite(probability) or probability < 0):
            raise ValueError("Invalid central continuation policy")
        native = view.native_actions[action]
        factor = 5. if ((choice == 1 and native == 0) or (choice == 2 and native == 1)
                       or (choice == 3 and native >= 2)) else 1.
        biased[int(action)] = float(probability) * factor
    mass = math.fsum(biased.values())
    if not mass > 0 or not math.isfinite(mass):
        raise ValueError("Empty central continuation policy")
    threshold, last = rng.random(), None
    for action, probability in biased.items():
        if probability > 0:
            last = action
        threshold -= probability / mass
        if threshold < 0:
            return action
    if last is None:
        raise ValueError("Empty continuation distribution")
    return last


class _Worlds:
    """Worker-local bounded worlds; the blueprint never enters this object."""
    def __init__(self, game, task, deadline):
        self.deadline, self.game = deadline, game
        self.worlds, self.decks, self.rngs, self.choices, self.tags = [], [], [], [], []
        self.results, self.live, self.views = [], [], []
        self.steps = 0
        bases = {}
        for group, key, cards, history, path, seed, nonce, repetitions, stratified, audit in task:
            _check(deadline)
            sample, boundary, c0, c1 = key
            base_key = sample, boundary
            if base_key not in bases:
                bases[base_key] = _rebuild(game, cards, history, path)
            base = bases[base_key]
            for repetition, (deck, action_seeds) in enumerate(rollout_randomness(
                    cards, seed=seed, nonce=nonce, sample=sample, boundary=boundary,
                    repetitions=repetitions, stratified_turns=stratified, audit=audit)):
                self.worlds.append(base.clone())
                self.decks.append(iter(deck))
                self.rngs.append(tuple(random.Random(s) for s in action_seeds))
                self.choices.append((c0, c1))
                self.tags.append((group, repetition))

    def advance(self, policies=None):
        _check(self.deadline)
        if policies is not None:
            if len(policies) != len(self.live):
                raise ValueError("Central inference row count changed")
            for i, view, policy in zip(self.live, self.views, policies):
                _check(self.deadline)
                action = _draw_action(view, policy, self.choices[i][view.actor], self.rngs[i][view.actor])
                self.worlds[i].apply_action(action)
        self.live, self.views = [], []
        self.steps += 1
        if self.steps > self.game.max_game_length() + 16:
            raise RuntimeError("Continuation exceeded engine hand-length bound")
        for i, state in enumerate(self.worlds):
            _check(self.deadline)
            if state is None:
                continue
            while not state.is_terminal() and state.is_chance_node():
                _check(self.deadline)
                state.apply_action(next(self.decks[i]))
            if state.is_terminal():
                values = state.returns()
                if not math.isfinite(values[0]) or abs(sum(values)) > 1e-8:
                    raise ValueError("Invalid continuation settlement")
                self.results.append((*self.tags[i], float(values[0]) / 100.))
                self.worlds[i] = None
            else:
                self.live.append(i)
                self.views.append(state.decision_view())
        return self.views


def _load_feature_encoder(metadata, game):
    if metadata is None:
        return None
    import torch
    from .features import encoder_from_metadata
    torch.set_num_threads(1)
    encoder = encoder_from_metadata(metadata)
    if encoder is None or tuple(encoder.action_menu) != tuple(game.action_menu):
        raise ValueError("Continuation feature encoder does not match its action menu")
    return encoder


def _encode_views(encoder, views, cache, deadline, *, capacity=8192):
    """Exact own-observation features; bounded cache owned by one rollout child."""
    from .modicum import information_key
    keys = [information_key(view) for view in views]
    found = {}
    for key, view in zip(keys, views):
        _check(deadline)
        if key not in cache and key not in found:
            row = np.asarray(encoder.encode_decision(view), dtype=np.float32)
            if row.ndim != 1 or row.shape[0] != encoder.policy_size or not np.isfinite(row).all():
                raise ValueError("Continuation feature encoder returned an invalid row")
            row.flags.writeable = False
            found[key] = row
    rows = np.stack([cache[key] if key in cache else found[key] for key in keys])
    cache.update(found)
    while len(cache) > capacity:
        cache.popitem(last=False)
    return rows, len(found), len(views) - len(found)


def encoded_blueprint_policies(oracle, views, features):
    """Same frozen network, masking and cache contract as BlueprintOracle.many.

    The candidate's workers compute only deterministic feature vectors. The
    network and all policy evaluation remain in this parent process. Keep the
    original 256-row neural batching to preserve its floating-point behavior.
    """
    from .modicum import information_key, normalise
    blueprint = oracle.blueprint
    features = np.asarray(features)
    if (features.shape != (len(views), blueprint.feature_encoder.policy_size)
            or features.dtype != np.float32 or not np.isfinite(features).all()):
        raise ValueError("Invalid worker feature matrix")
    keys = [information_key(view) for view in views]
    missing = {key: (view, row) for key, view, row in zip(keys, views, features) if key not in oracle.cache}
    found = {}
    items = list(missing.items())
    torch = blueprint._torch
    for offset in range(0, len(items), 256):
        oracle.check_budget()
        batch = items[offset:offset + 256]
        encoded = np.stack([row for _, (_, row) in batch])
        masks = np.asarray([view.legal_mask for _, (view, _) in batch], dtype=bool)
        with torch.inference_mode():
            logits = blueprint.model(torch.as_tensor(encoded, dtype=torch.float32))
            mask = torch.as_tensor(masks, dtype=torch.bool)
            values = torch.softmax(logits.masked_fill(~mask, -1e21), dim=-1).cpu().numpy()
        policies = [normalise({action: float(row[action]) for action, legal in enumerate(view.legal_mask) if legal})
                    for row, (_, (view, _)) in zip(values, batch)]
        oracle.rows += len(batch)
        found.update((key, policy) for (key, _), policy in zip(batch, policies))
    result = [oracle.cache[key] if key in oracle.cache else found[key] for key in keys]
    oracle.cache.update(found)
    while len(oracle.cache) > oracle.capacity:
        oracle.cache.popitem(last=False)
    return result


def _worker_main(connection, action_menu, parent_pid, feature_encoder_metadata=None):
    try:
        _parent_death_guard(parent_pid)
        from .game import load_hunl_game
        game = load_hunl_game(action_menu)
        encoder = _load_feature_encoder(feature_encoder_metadata, game)
        feature_cache = OrderedDict()
        connection.send(("ready", os.getpid()))
        reported_cpu = time.process_time()
        while True:
            message = connection.recv()
            if message[0] == "stop":
                break
            if message[0] == "reset":
                cpu = time.process_time()
                connection.send(("reset", {"worker_cpu_seconds": cpu - reported_cpu}))
                reported_cpu = cpu
                continue
            if message[0] == "encoder":
                _, metadata, deadline = message
                _check(deadline)
                encoder = _load_feature_encoder(metadata, game)
                feature_cache.clear()
                _check(deadline)
                connection.send(("encoder", os.getpid()))
                reported_cpu = time.process_time()
                continue
            if message[0] != "task":
                raise ValueError("Unexpected continuation command")
            _, task_id, task, deadline = message
            try:
                started = time.monotonic()
                worlds = _Worlds(game, task, deadline)
                setup = time.monotonic() - started
                policies = None
                while True:
                    started = time.monotonic()
                    views = worlds.advance(policies)
                    stepping = time.monotonic() - started
                    feature_seconds = 0.
                    encoded_rows = cache_hits = 0
                    features = None
                    if views and encoder is not None:
                        started = time.monotonic()
                        features, encoded_rows, cache_hits = _encode_views(encoder, views, feature_cache, deadline)
                        feature_seconds = time.monotonic() - started
                    cpu = time.process_time()
                    metrics = dict(setup_seconds=setup, stepping_seconds=stepping,
                        feature_encoding_seconds=feature_seconds, feature_encoded_rows=encoded_rows,
                        feature_cache_hits=cache_hits, worker_cpu_seconds=cpu - reported_cpu)
                    reported_cpu, setup = cpu, 0.
                    if not views:
                        connection.send(("done", task_id, worlds.results, metrics))
                        break
                    # DecisionView contains one actor's private holding only.
                    connection.send(("views", task_id, views, metrics) if features is None
                                    else ("features", task_id, (views, features), metrics))
                    response = connection.recv()
                    if response[0] == "stop":
                        return
                    if response[0] == "reset":
                        cpu = time.process_time()
                        connection.send(("reset", {"worker_cpu_seconds": cpu - reported_cpu}))
                        reported_cpu = cpu
                        break
                    if response[:2] != ("policies", task_id):
                        raise ValueError("Inference response belongs to another task")
                    policies = response[2]
            except SearchBudgetExpired:
                connection.send(("expired",))
            finally:
                # Release every hypothetical world before accepting new work.
                worlds = policies = None
    except (EOFError, BrokenPipeError):
        pass
    except SearchBudgetExpired:
        try:
            connection.send(("expired",))
        except (EOFError, BrokenPipeError, OSError):
            pass
    except BaseException as exc:
        try:
            connection.send(("error", type(exc).__name__, str(exc)))
        except (EOFError, BrokenPipeError, OSError):
            pass
    finally:
        connection.close()


class ContinuationWorkerPool:
    def __init__(self, workers, *, max_worlds_per_worker=128):
        self.workers = _integer(workers, "workers", 1, 32)
        self.max_worlds_per_worker = _integer(max_worlds_per_worker, "max_worlds_per_worker", 2, 512)
        self.processes, self.connections = [], []
        self.action_menu, self.closed, self.busy = None, False, False
        self.feature_encoder_metadata = None
        self.owner_pid = os.getpid()
        self.startup_seconds = 0.
        self.last_reset_metrics = {}

    @property
    def worker_pids(self):
        return tuple(p.pid for p in self.processes if p.pid is not None)

    def start(self, action_menu, *, deadline=math.inf, feature_encoder_metadata=None):
        if self.closed or os.getpid() != self.owner_pid:
            raise RuntimeError("Continuation pool is closed or belongs to another process")
        action_menu = tuple(action_menu)
        if self.processes:
            if action_menu != self.action_menu or not all(p.is_alive() for p in self.processes):
                self.cancel()
                raise RuntimeError("Continuation worker pool is unavailable or has another game")
            if feature_encoder_metadata is not None:
                self.configure_encoder(feature_encoder_metadata, deadline=deadline)
            return self
        _check(deadline)
        started = time.monotonic()
        self.action_menu = action_menu
        if feature_encoder_metadata is not None:
            self.feature_encoder_metadata = feature_encoder_metadata
        feature_encoder_metadata = self.feature_encoder_metadata
        context = mp.get_context("spawn")
        try:
            for _ in range(self.workers):
                _check(deadline)
                parent, child = context.Pipe()
                process = context.Process(target=_worker_main,
                    args=(child, action_menu, self.owner_pid, feature_encoder_metadata),
                    name="flop-continuation", daemon=True)
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    child.close()
                    raise
                child.close()
                self.processes.append(process)
                self.connections.append(parent)
            pending = set(self.connections)
            startup_deadline = min(deadline, started + 60.)
            while pending:
                _check(startup_deadline)
                for connection in wait(list(pending), timeout=min(.02, max(0., startup_deadline - time.monotonic()))):
                    message = connection.recv()
                    if message[0] != "ready":
                        raise RuntimeError(f"Continuation worker initialization failed: {message}")
                    pending.remove(connection)
                if not all(p.is_alive() for p in self.processes):
                    raise RuntimeError("Continuation worker exited during initialization")
        except BaseException:
            self.cancel()
            raise
        self.startup_seconds += time.monotonic() - started
        return self

    def configure_encoder(self, metadata, *, deadline=math.inf):
        if metadata == self.feature_encoder_metadata:
            return self
        if self.closed or self.busy or self.feature_encoder_metadata is not None:
            raise RuntimeError("Cannot change the encoder of an active/initialized continuation pool")
        if not self.processes:
            self.feature_encoder_metadata = metadata
            return self
        until = min(deadline, time.monotonic() + 60.)
        try:
            for connection in self.connections:
                connection.send(("encoder", metadata, until))
            pending = set(self.connections)
            while pending:
                _check(until)
                for connection in wait(list(pending), timeout=min(.02, max(0., until - time.monotonic()))):
                    message = connection.recv()
                    if message[0] != "encoder":
                        raise RuntimeError(f"Continuation encoder initialization failed: {message}")
                    pending.remove(connection)
                if not all(process.is_alive() for process in self.processes):
                    raise RuntimeError("Continuation worker exited during encoder initialization")
            self.feature_encoder_metadata = metadata
            return self
        except BaseException:
            self.cancel()
            raise

    def reset(self, *, timeout=.5):
        """Discard a whole unfinished batch, retaining healthy idle children.

        The bounded reset drains replies before acknowledging idle state. A
        stuck/dead process instead closes the entire pool; no task survives.
        """
        self.last_reset_metrics = {}
        if self.closed:
            return False
        if not self.processes:
            self.busy = False
            return True
        until = time.monotonic() + timeout
        try:
            for connection in self.connections:
                connection.send(("reset",))
            pending = set(self.connections)
            while pending:
                if time.monotonic() >= until or not all(p.is_alive() for p in self.processes):
                    raise RuntimeError("Continuation reset did not complete")
                for connection in wait(list(pending), timeout=min(.01, max(0., until - time.monotonic()))):
                    message = connection.recv()
                    if message[0] == "reset":
                        metrics = message[1]
                        pending.remove(connection)
                    elif message[0] in ("views", "features", "done"):
                        metrics = message[3]
                    elif message[0] == "expired":
                        continue
                    else:
                        raise RuntimeError("Invalid response during continuation reset")
                    for name, value in metrics.items():
                        self.last_reset_metrics[name] = self.last_reset_metrics.get(name, 0.) + value
            self.busy = False
            return True
        except BaseException:
            self.close()
            return False

    def close(self):
        if self.closed:
            return not any(p.is_alive() for p in self.processes)
        self.closed = True
        # Terminate all first, then share one bounded join budget. This works
        # even when a worker is blocked writing an inference request.
        for process in self.processes:
            if process.is_alive():
                process.terminate()
        until = time.monotonic() + .2
        for process in self.processes:
            process.join(timeout=max(0., until - time.monotonic()))
        for process in self.processes:
            if process.is_alive():
                process.kill()
        until = time.monotonic() + .2
        for process in self.processes:
            process.join(timeout=max(0., until - time.monotonic()))
        for connection in self.connections:
            connection.close()
        self.busy = False
        stopped = not any(p.is_alive() for p in self.processes)
        if not stopped:
            raise RuntimeError("Continuation child shutdown could not be verified")
        return stopped

    cancel = close


_POOLS = {}


def get_worker_pool(workers, *, action_menu=None, deadline=math.inf, feature_encoder_metadata=None):
    """One shared pool per match process; warm it before the decision clock."""
    key = os.getpid(), _integer(workers, "workers", 1, 32)
    pool = _POOLS.get(key)
    if pool is None or pool.closed:
        pool = _POOLS[key] = ContinuationWorkerPool(workers)
    if action_menu is not None:
        pool.start(action_menu, deadline=deadline, feature_encoder_metadata=feature_encoder_metadata)
    return pool


def shutdown_worker_pools():
    stopped = True
    for key, pool in list(_POOLS.items()):
        if key[0] == os.getpid():
            stopped = pool.close() and stopped
            del _POOLS[key]
    return stopped


atexit.register(shutdown_worker_pools)


class BalancedContinuations:
    """BatchedContinuations-compatible evaluator, without shipping the oracle.

    `close()` releases this evaluator, not its shared match pool. The match
    process must call shutdown_worker_pools() in finally. Deadlines atomically
    discard pending worlds and reset healthy children. Protocol/worker errors
    close the pool; a later get_worker_pool() creates a fresh one.
    """
    def __init__(self, oracle, tree, *, seed, repetitions=2, deadline=math.inf,
                 workers=4, uncertainty_stride=16, pool=None, stratified_turns=True,
                 max_requests=65536, max_total_worlds=131072):
        self.oracle, self.tree, self.seed = oracle, tree, seed
        self.repetitions = _integer(repetitions, "repetitions", 1, 64)
        self.uncertainty_stride = _integer(uncertainty_stride, "uncertainty_stride", 0, 2**31 - 1)
        if stratified_turns and repetitions % 2:
            raise ValueError("Stratified continuations require an even repetition count")
        self.stratified_turns = bool(stratified_turns)
        self.deadline, self.workers = deadline, workers
        self.pool = pool if pool is not None else get_worker_pool(workers)
        self.max_requests = _integer(max_requests, "max_requests", 1, 262144)
        self.max_total_worlds = _integer(max_total_worlds, "max_total_worlds", 1, 1048576)
        self.rollouts = self.inference_batches = self.unique_requests = self.mcse_count = 0
        self.mcse_sum = self.mcse_squared_sum = 0.
        self.last_estimates = {}
        self.setup_seconds = self.stepping_seconds = self.worker_cpu_seconds = 0.
        self.inference_seconds = self.ipc_seconds = self.parent_cpu_seconds = 0.
        self.feature_encoding_seconds = 0.
        self.feature_encoded_rows = self.feature_cache_hits = 0
        self.worker_reset_seconds = 0.
        self.worker_tasks = self.peak_active_workers = self.balanced_turn_pairs = 0
        self.evaluations = self.aborted_evaluations = 0
        self.closed = False

    def _plan(self, samples, requests, nonce):
        requests = np.asarray(requests)
        if requests.ndim != 2 or requests.shape[1] != 4 or requests.dtype.kind not in "iu":
            raise ValueError("Expected integer sample/boundary/seat-choice requests")
        if len(requests) > self.max_requests:
            raise MemoryError("Continuation request limit exceeded")
        keys = list(dict.fromkeys(map(tuple, requests.tolist())))
        if not keys:
            return requests, keys, [], []
        if not 1 <= len(samples) <= 1024:
            raise ValueError("Expected 1..1024 hypothetical private deals")
        width = 2 if self.stratified_turns else 1
        specs, counts = [], []
        total = 0
        for group, key in enumerate(keys):
            _check(self.deadline)
            sample, boundary, c0, c1 = key
            if (not 0 <= sample < len(samples) or boundary not in self.tree.boundaries
                    or c0 not in range(4) or c1 not in range(4)):
                raise ValueError("Unknown rollout sample, boundary, or continuation choice")
            state = samples[sample]
            cards, history = tuple(state._cards), tuple(state._public_history)
            if len(cards) != 7 or len(set(cards)) != 7 or any(not 0 <= c < 52 for c in cards):
                raise ValueError("Incompatible hypothetical flop cards")
            identity = self.seed, nonce, sample, boundary, cards
            audit = bool(self.repetitions == width and self.uncertainty_stride
                         and _seed((identity, "uncertainty", c0, c1)) % self.uncertainty_stride == 0)
            count = self.repetitions + width * audit
            if count > self.pool.max_worlds_per_worker:
                raise MemoryError("One payoff cell exceeds the worker world limit")
            total += count
            if total > self.max_total_worlds:
                raise MemoryError("Continuation world limit exceeded")
            counts.append(count)
            specs.append((group, key, cards, history, tuple(self.tree.boundaries[boundary]),
                          self.seed, nonce, self.repetitions, self.stratified_turns, audit))
        return requests, keys, specs, counts

    def _finish(self, requests, keys, results):
        width = 2 if self.stratified_turns else 1
        estimates, means, mcse = {}, {}, []
        for key, values in zip(keys, results):
            if any(v is None or not math.isfinite(v) for v in values):
                raise RuntimeError("Incomplete continuation minibatch")
            primary = values[:self.repetitions]
            means[key] = float(np.mean(primary))
            units = np.asarray(values).reshape(-1, width).mean(axis=1)
            variance = float(np.var(units, ddof=1) / (self.repetitions // width)) if len(units) > 1 else None
            estimates[key] = dict(mean_bb=means[key], samples=self.repetitions,
                audit_samples=len(values) - self.repetitions, variance_of_mean_bb2=variance,
                independent_primary_units=self.repetitions // width,
                uncertainty_unit="independent stratified pair mean" if width == 2 else "independent rollout")
            if variance is not None:
                mcse.append(math.sqrt(variance))
        _check(self.deadline)
        # All externally visible payoff/cell counters commit only after every
        # required world and deadline check, matching the native atomic batch.
        self.last_estimates = estimates
        self.rollouts += sum(map(len, results))
        self.unique_requests += len(keys)
        self.mcse_count += len(mcse)
        self.mcse_sum += sum(mcse)
        self.mcse_squared_sum += sum(v * v for v in mcse)
        self.balanced_turn_pairs += sum(map(len, results)) // 2 if width == 2 else 0
        self.evaluations += 1
        return np.asarray([means[tuple(key)] for key in requests.tolist()])

    def evaluate(self, samples, requests, *, nonce):
        if self.closed:
            raise RuntimeError("Continuation evaluator is closed")
        self.last_estimates = {}
        requests, keys, specs, counts = self._plan(samples, requests, nonce)
        if not keys:
            return np.zeros(0)
        pool = self.pool
        if pool.busy:
            raise RuntimeError("Continuation pool already has an active evaluation")
        started_cpu = time.process_time()
        try:
            blueprint = getattr(self.oracle, "blueprint", None)
            encoder = getattr(blueprint, "feature_encoder", None)
            metadata = (encoder.metadata() if encoder is not None and hasattr(blueprint, "model")
                        and hasattr(self.oracle, "cache") else None)
            pool.start(samples[0].get_game().action_menu, deadline=self.deadline,
                       feature_encoder_metadata=metadata)
            pool.busy = True
            results = [[None] * count for count in counts]
            tasks = deque()
            chunk, worlds = [], 0
            # Spread even a small minibatch across the available cores, while
            # respecting the hard per-process world bound.
            chunk_limit = max(max(counts), min(pool.max_worlds_per_worker,
                                              math.ceil(sum(counts) / pool.workers)))
            for spec, count in zip(specs, counts):
                if chunk and worlds + count > chunk_limit:
                    tasks.append(chunk)
                    chunk, worlds = [], 0
                chunk.append(spec)
                worlds += count
            if chunk:
                tasks.append(chunk)
            active, next_task = {}, 0
            while tasks or active:
                _check(self.deadline)
                for i, connection in enumerate(pool.connections):
                    if i not in active and tasks:
                        started = time.monotonic()
                        connection.send(("task", next_task, tasks.popleft(), self.deadline))
                        self.ipc_seconds += time.monotonic() - started
                        active[i] = next_task
                        next_task += 1
                        self.worker_tasks += 1
                self.peak_active_workers = max(self.peak_active_workers, len(active))
                # Independent rollout tasks need not wait for every other
                # worker at each poker decision. Respond to the ready subset,
                # then immediately refill completed workers. The oracle is
                # frozen and native commit still requires the entire batch.
                queries, encoded_queries = {}, {}
                ready = wait([pool.connections[i] for i in active],
                             timeout=min(.02, max(0., self.deadline - time.monotonic())))
                for connection in ready:
                    i = pool.connections.index(connection)
                    started = time.monotonic()
                    message = connection.recv()
                    self.ipc_seconds += time.monotonic() - started
                    if message[0] == "expired":
                        raise SearchBudgetExpired("continuation worker reached deadline")
                    if message[0] == "error":
                        raise RuntimeError(f"Continuation worker failed: {message[1]}: {message[2]}")
                    if message[0] not in ("done", "views", "features") or message[1] != active[i]:
                        raise RuntimeError("Continuation worker returned an unexpected task")
                    for name, value in message[3].items():
                        setattr(self, name, getattr(self, name) + value)
                    if message[0] == "done":
                        for group, repetition, value in message[2]:
                            if results[group][repetition] is not None:
                                raise RuntimeError("Duplicate continuation settlement")
                            results[group][repetition] = value
                        del active[i]
                    else:
                        if message[0] == "features":
                            queries[i], encoded_queries[i] = message[2]
                        else:
                            queries[i] = message[2]
                if not all(p.is_alive() for p in pool.processes):
                    raise RuntimeError("Continuation worker exited before completing its batch")
                if queries:
                    order = sorted(queries)
                    views = [view for i in order for view in queries[i]]
                    _check(self.deadline)
                    started = time.monotonic()
                    if encoded_queries and metadata is not None:
                        if set(encoded_queries) != set(queries):
                            raise RuntimeError("Mixed encoded and unencoded continuation queries")
                        encoded = np.concatenate([encoded_queries[i] for i in order])
                        policies = encoded_blueprint_policies(self.oracle, views, encoded)
                    else:
                        policies = self.oracle.many(views)
                    self.inference_seconds += time.monotonic() - started
                    self.inference_batches += 1
                    _check(self.deadline)
                    if len(policies) != len(views):
                        raise ValueError("Central oracle returned an incomplete batch")
                    offset = 0
                    for i in order:
                        end = offset + len(queries[i])
                        started = time.monotonic()
                        pool.connections[i].send(("policies", active[i], policies[offset:end]))
                        self.ipc_seconds += time.monotonic() - started
                        offset = end
            return self._finish(requests, keys, results)
        except SearchBudgetExpired:
            self.aborted_evaluations += 1
            self.last_estimates = {}
            started = time.monotonic()
            pool.reset()
            self.worker_reset_seconds += time.monotonic() - started
            for name, value in pool.last_reset_metrics.items():
                setattr(self, name, getattr(self, name) + value)
            raise
        except BaseException:
            self.aborted_evaluations += 1
            self.last_estimates = {}
            pool.cancel()
            raise
        finally:
            self.parent_cpu_seconds += time.process_time() - started_cpu
            pool.busy = False

    def serial_reference(self, samples, requests, *, nonce):
        """Sequential diagnostic reference; does not create or use workers."""
        requests, keys, specs, counts = self._plan(samples, requests, nonce)
        if not keys:
            return np.zeros(0)
        results = [[None] * count for count in counts]
        game = samples[0].get_game()
        # One trajectory at a time: deliberately independent of worker waves
        # and central query batching, while sharing the declared random law.
        for spec in specs:
            group, key, cards, history, path, seed, nonce, repetitions, stratified, audit = spec
            base = _rebuild(game, cards, history, path)
            for repetition, (deck, action_seeds) in enumerate(rollout_randomness(cards,
                    seed=seed, nonce=nonce, sample=key[0], boundary=key[1],
                    repetitions=repetitions, stratified_turns=stratified, audit=audit)):
                state, cards_left = base.clone(), iter(deck)
                rngs = tuple(random.Random(s) for s in action_seeds)
                for _ in range(game.max_game_length() + 16):
                    _check(self.deadline)
                    if state.is_terminal():
                        results[group][repetition] = float(state.returns()[0]) / 100.
                        break
                    if state.is_chance_node():
                        state.apply_action(next(cards_left))
                    else:
                        view = state.decision_view()
                        policy = self.oracle.many([view])[0]
                        state.apply_action(_draw_action(view, policy, key[2 + view.actor], rngs[view.actor]))
                else:
                    raise RuntimeError("Scalar continuation exceeded hand bound")
        return self._finish(requests, keys, results)

    def diagnostics(self):
        names = ("setup_seconds", "stepping_seconds", "worker_cpu_seconds", "inference_seconds",
                 "ipc_seconds", "parent_cpu_seconds", "worker_tasks", "peak_active_workers",
                 "balanced_turn_pairs", "evaluations", "aborted_evaluations", "worker_reset_seconds",
                 "feature_encoding_seconds", "feature_encoded_rows", "feature_cache_hits")
        return {**{name: getattr(self, name) for name in names}, "worker_count": self.pool.workers}

    def cancel(self):
        self.last_estimates = {}
        return self.pool.cancel()

    def close(self):
        self.closed = True
        if self.pool.busy:
            return self.pool.cancel()
        return True


ParallelContinuations = BalancedContinuations
