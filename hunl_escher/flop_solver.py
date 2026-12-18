"""Compiled sampled flop CFR; poker dealing and continuation rollouts are adapters.

The public tree has no private-card data. Each sampled compatible private deal
supplies two fixed bucket labels and the exact target/proposal importance ratio.
Both player traversals use one frozen strategy, and one minibatch constitutes
ONE learning round. Parallel samples are not reported as sequential CFR rounds.

At every betting-round boundary both players choose a hidden continuation. The
second player's information set excludes the first player's choice. Choices
are indexed by public boundary and own bucket, never by the opponent's holding.

prepare() freezes a sampled traversal and returns only the rollout cells it
needs. commit() accepts their seat-zero utilities in big blinds. An interrupted,
nonfinite or incomplete batch cannot change regrets, averages or visit counts.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import threading
import time

import numpy as np

from .search_cfr import SearchBudgetExpired


_LIBRARY = None
_COMPILE_LOCK = threading.Lock()
BACKEND_REVISION = 3


def _library():
    global _LIBRARY
    with _COMPILE_LOCK:
        if _LIBRARY is not None:
            return _LIBRARY
        source = Path(__file__).with_name('flop_kernel.cpp')
        compiler = shutil.which(os.environ.get('CXX', 'c++'))
        if compiler is None:
            raise RuntimeError('Flop search requires a C++17 compiler')
        fingerprint = hashlib.sha256(source.read_bytes() + os.uname().machine.encode()
                                     + compiler.encode()).hexdigest()[:24]
        directory = Path(tempfile.gettempdir()) / 'hunl-flop-kernels'
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f'kernel-{fingerprint}.so'
        if not target.exists():
            fd, temporary = tempfile.mkstemp(prefix='building-', suffix='.so', dir=directory)
            os.close(fd)
            try:
                subprocess.run([compiler, '-std=c++17', '-O3', '-DNDEBUG', '-fPIC',
                                '-shared', '-pthread', str(source), '-o', temporary],
                               check=True, capture_output=True, text=True, timeout=120)
                os.replace(temporary, target)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
        lib = ctypes.CDLL(str(target))
        pointer, integer = ctypes.c_void_p, ctypes.c_int
        lib.hunl_flop_create.argtypes = [integer, integer, integer, ctypes.c_double, ctypes.c_double, pointer, pointer,
            integer, pointer, integer, pointer, pointer, pointer, ctypes.c_uint64]
        lib.hunl_flop_create.restype = pointer
        lib.hunl_flop_destroy.argtypes = [pointer]
        lib.hunl_flop_destroy.restype = None
        lib.hunl_flop_discard.argtypes = [pointer]
        lib.hunl_flop_discard.restype = None
        lib.hunl_flop_prepare.argtypes = [pointer, integer, pointer, pointer, pointer, ctypes.c_double]
        lib.hunl_flop_prepare.restype = integer
        lib.hunl_flop_requests.argtypes = [pointer, pointer]
        lib.hunl_flop_requests.restype = None
        lib.hunl_flop_commit.argtypes = [pointer, pointer, integer, ctypes.c_double]
        lib.hunl_flop_commit.restype = integer
        lib.hunl_flop_snapshot.argtypes = [pointer, integer] + [pointer] * 5
        lib.hunl_flop_snapshot.restype = None
        lib.hunl_flop_stats.argtypes = [pointer, pointer]
        lib.hunl_flop_stats.restype = None
        lib.hunl_flop_support.argtypes = [pointer, integer] + [pointer] * 4
        lib.hunl_flop_support.restype = None
        _LIBRARY = lib
        return lib


def warmup_compiled():
    """Compile during worker initialization, outside any decision budget."""
    _library()
    source = Path(__file__).with_name('flop_kernel.cpp')
    return {'compiled_backend': 'cpp17_sampled_bilateral_flop_cfr',
            'backend_revision': BACKEND_REVISION,
            'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'architecture': os.uname().machine,
            'compiler': shutil.which(os.environ.get('CXX', 'c++')),
            'parallelism': 'persistent native team across frozen-profile private-deal samples',
            'averaging': 'linear minibatch weight; importance-weighted SIMPLE averages',
            'regrets': 'ordinary sampled regrets, or optional public virtual-action blueprint constraint; blueprint when positive regret mass is zero',
            'supports_public_blueprint_constraint': True}


def _integer(value, name, minimum=0, maximum=2**31 - 1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f'{name} must be an integer')
    value = int(value)
    if not minimum <= value <= maximum:
        raise ValueError(f'{name} must be in {minimum}..{maximum}')
    return value


def _remaining(deadline):
    if deadline is None:
        return 86400.
    if not math.isfinite(deadline):
        raise ValueError('deadline must be a finite monotonic timestamp')
    return max(0., float(deadline) - time.monotonic())


class FlopSolver:
    """Frozen-profile minibatch external-sampling CFR for a public flop tree.

    ``nodes`` is a list rooted at index zero, with records:
      * {kind:'decision', player:0/1, actions:[ids], children:[node_ids]}
      * {kind:'boundary', boundary:unique_id}: four hidden choices per seat
      * {kind:'terminal', value:seat_zero_utility_bb}: e.g. a folded pot
      * {kind:'rollout', boundary:unique_id}: all-in chance to showdown, no choices

    Every public tree node has a separate information set per acting player's
    bucket. A boundary creates exactly two tables, one per seat; the table for
    seat one is shared across seat zero's four unobserved choices. Action labels
    are retained for callers; native children use their ordered array indices.

    ``priors[node_id]`` is a finite [buckets, action_count] nonnegative array.
    Both priors and returned strategies are normalized independently by row.
    Blueprint priors are retained whenever regret matching has no positive mass.

    With action_exploration > 0, non-traverser actions use the full-support
    proposal q=(1-epsilon)*strategy+epsilon*sampling_prior. Public sampling
    priors may deliberately favor check/call; hidden continuation sampling stays
    uniform. Exact target/proposal factors correct ancestor values and
    descendant updates. These proposals do not change the target poker game.

    Optional public_blueprint_floor constrains each public strategy to
    beta*blueprint+(1-beta)*regret_matching. Correct virtual-action regrets
    optimize this constrained abstract game; hidden choices are unrestricted.
    Zero retains the original solver exactly.
    """
    def __init__(self, nodes, priors, *, buckets=128, threads=12, seed=0,
                 action_exploration=0., public_proposal_priors=None,
                 public_blueprint_floor=0.,
                 max_memory_bytes=16 * 1024**3):
        self.buckets = _integer(buckets, 'buckets', 1, 4096)
        self.threads = _integer(threads, 'threads', 1, 256)
        self.max_memory_bytes = _integer(max_memory_bytes, 'max_memory_bytes', 1, 2**63 - 1)
        self.action_exploration = float(action_exploration)
        if not math.isfinite(self.action_exploration) or not 0. <= self.action_exploration <= 1.:
            raise ValueError('action_exploration must be finite and between zero and one')
        self.public_blueprint_floor = float(public_blueprint_floor)
        if not math.isfinite(self.public_blueprint_floor) or not 0. <= self.public_blueprint_floor < 1.:
            raise ValueError('public_blueprint_floor must be finite and in [0,1)')
        self.rng = random.Random(_integer(seed, 'seed', 0, 2**64 - 1))
        self.nodes = [dict(node) for node in nodes]
        if not self.nodes or len(self.nodes) > 100000:
            raise ValueError('public tree must contain 1..100000 nodes')
        self.actions = {}
        self._node_tables, self._continuation_tables = {}, {}
        self._table_actions, self._priors, self._sampling_priors = [], [], []
        public_proposal_priors = {} if public_proposal_priors is None else dict(public_proposal_priors)
        packed = np.zeros((len(self.nodes), 8), dtype=np.int32)
        constants = np.zeros(len(self.nodes), dtype=np.float64)
        edges, parents, boundary_ids = [], np.zeros(len(self.nodes), dtype=np.int64), set()

        def table(array, count, sampling_prior=None):
            values = np.asarray(array, dtype=np.float64)
            if values.shape != (self.buckets, count):
                raise ValueError(f'prior shape must be {(self.buckets, count)}')
            if not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError('priors must be finite and nonnegative')
            mass = values.sum(axis=1, keepdims=True)
            if not np.isfinite(mass).all() or np.any(mass <= 0):
                raise ValueError('every prior row needs positive finite mass')
            result = len(self._table_actions)
            self._table_actions.append(count)
            self._priors.append(np.ascontiguousarray(values / mass))
            if sampling_prior is None:
                proposal = np.full((self.buckets, count), 1. / count)
            else:
                proposal = np.asarray(sampling_prior, dtype=np.float64)
                if proposal.shape == (count,):
                    proposal = np.broadcast_to(proposal, (self.buckets, count))
                if (proposal.shape != (self.buckets, count) or not np.isfinite(proposal).all()
                        or np.any(proposal <= 0)):
                    raise ValueError('public sampling priors must have positive finite mass on every action')
                total = proposal.sum(axis=1, keepdims=True)
                if not np.isfinite(total).all():
                    raise ValueError('public sampling prior has nonfinite total mass')
                proposal = proposal / total
            self._sampling_priors.append(np.ascontiguousarray(proposal))
            return result

        for index, node in enumerate(self.nodes):
            kind = node.get('kind', 'decision')
            if kind == 'decision':
                player = _integer(node.get('player'), 'player', 0, 1)
                actions = tuple(_integer(a, 'action') for a in node.get('actions', ()))
                children = tuple(_integer(c, 'child', 0, len(self.nodes) - 1)
                                 for c in node.get('children', ()))
                if not actions or len(actions) > 64 or len(set(actions)) != len(actions):
                    raise ValueError('decision actions must be unique, with 1..64 entries')
                if len(children) != len(actions):
                    raise ValueError('each decision action must have one child')
                if index not in priors:
                    raise ValueError(f'missing blueprint prior at node {index}')
                table_id = table(priors[index], len(actions), public_proposal_priors.get(index))
                self.actions[index], self._node_tables[index] = actions, table_id
                packed[index, :5] = (0, player, len(edges), len(actions), table_id)
                edges.extend(children)
                for child in children:
                    parents[child] += 1
            elif kind == 'terminal':
                value = float(node.get('value', float('nan')))
                if not math.isfinite(value):
                    raise ValueError('terminal value must be finite')
                constants[index] = value
                packed[index, 0] = 2
            elif kind in ('boundary', 'rollout'):
                boundary = _integer(node.get('boundary'), 'boundary')
                if boundary in boundary_ids:
                    raise ValueError('distinct public nodes must have unique boundary IDs')
                boundary_ids.add(boundary)
                packed[index, 0], packed[index, 6] = (1 if kind == 'boundary' else 3), boundary
                if kind == 'boundary':
                    for player in (0, 1):
                        table_id = table(np.ones((self.buckets, 4)), 4)
                        self._continuation_tables[boundary, player] = table_id
                        packed[index, 4 + player] = table_id
            else:
                raise ValueError(f'unknown public node kind: {kind!r}')
        if parents[0] != 0 or np.any(parents[1:] != 1):
            raise ValueError('public histories must form a rooted tree, without shared children')
        seen, stack = set(), [(0, 0)]
        while stack:
            index, depth = stack.pop()
            if index in seen or depth > 256:
                raise ValueError('public tree must be acyclic with depth <= 256')
            seen.add(index)
            stack.extend((child, depth + 1) for child in self.nodes[index].get('children', ()))
        if len(seen) != len(self.nodes):
            raise ValueError('every public node must be reachable from root')
        if set(priors) != set(self._node_tables):
            raise ValueError('priors must refer exactly to decision nodes')
        if set(public_proposal_priors) - set(self._node_tables):
            raise ValueError('public sampling priors may refer only to public decision nodes')
        counts = np.ascontiguousarray(self._table_actions, dtype=np.int32)
        prior = np.concatenate([a.ravel() for a in self._priors]) if self._priors else np.empty(0)
        sampling_prior = (np.concatenate([a.ravel() for a in self._sampling_priors])
                          if self._sampling_priors else np.empty(0))
        edges = np.ascontiguousarray(edges, dtype=np.int32)
        self.library = _library()
        self._handle = self.library.hunl_flop_create(len(self.nodes), self.buckets, self.threads,
            self.action_exploration, self.public_blueprint_floor,
            packed.ctypes.data, edges.ctypes.data, len(edges), constants.ctypes.data,
            len(counts), counts.ctypes.data, prior.ctypes.data, sampling_prior.ctypes.data,
            self.max_memory_bytes)
        if not self._handle:
            raise MemoryError('Unable to construct native flop solver within the memory bound')
        self._pending = None
        self._closed = False
        self._saved_diagnostics = {}
        self._prepare_seconds = self._commit_seconds = 0.

    def _open(self):
        if self._closed:
            raise RuntimeError('flop solver is closed')

    def prepare(self, bucket_pairs, importance_weights, *, deadline=None, seeds=None):
        """Return int32 [request,4]: sample, boundary, seat0 choice, seat1 choice.

        The adapter must sample compatible exact hands, then map each hand to
        its fixed own bucket. Importance weights correct the JOINT private-deal
        distribution, not the separately sampled marginal distributions.
        """
        self._open()
        if self._pending is not None:
            raise RuntimeError('commit or discard the outstanding batch before preparing another')
        pairs = np.asarray(bucket_pairs)
        if pairs.ndim != 2 or pairs.shape[1] != 2 or not 1 <= len(pairs) <= 1024:
            raise ValueError('bucket_pairs must have shape [1..1024,2]')
        if pairs.dtype.kind not in 'iu' or np.any(pairs < 0) or np.any(pairs >= self.buckets):
            raise ValueError('bucket labels must be integers inside the configured abstraction')
        pairs = np.ascontiguousarray(pairs, dtype=np.int32)
        weights = np.ascontiguousarray(importance_weights, dtype=np.float64)
        if weights.shape != (len(pairs),) or not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError('every sample requires a positive finite target/proposal ratio')
        if seeds is None:
            seeds = [self.rng.getrandbits(64) for _ in range(len(pairs))]
        else:
            seeds = [_integer(s, 'sample seed', 0, 2**64 - 1) for s in seeds]
        seeds = np.ascontiguousarray(seeds, dtype=np.uint64)
        if seeds.shape != (len(pairs),):
            raise ValueError('one deterministic seed is required per private-deal sample')
        started = time.monotonic()
        code = self.library.hunl_flop_prepare(self._handle, len(pairs), pairs.ctypes.data,
            weights.ctypes.data, seeds.ctypes.data, _remaining(deadline))
        self._prepare_seconds += time.monotonic() - started
        if code == -1:
            raise SearchBudgetExpired('flop minibatch preparation reached its deadline')
        if code == -3:
            raise MemoryError('flop traversal exceeds its configured working-memory budget')
        if code < 0:
            raise RuntimeError('native flop traversal failed without committing updates')
        requests = np.empty((code, 4), dtype=np.int32)
        self.library.hunl_flop_requests(self._handle, requests.ctypes.data)
        self._pending = len(requests)
        return requests

    def commit(self, values, *, deadline=None):
        """Atomically publish one complete minibatch; False means deadline cancellation."""
        self._open()
        if self._pending is None:
            raise RuntimeError('prepare a batch before committing its continuation values')
        result = np.ascontiguousarray(values, dtype=np.float64)
        if result.shape != (self._pending,) or not np.isfinite(result).all():
            self.discard()
            raise ValueError('provide one finite seat-zero payoff per requested cell')
        started = time.monotonic()
        code = self.library.hunl_flop_commit(self._handle, result.ctypes.data, len(result),
                                             _remaining(deadline))
        self._commit_seconds += time.monotonic() - started
        self._pending = None
        if code < 0:
            raise ValueError('nonfinite or invalid native update; minibatch was discarded')
        return bool(code)

    def discard(self):
        self._open()
        self.library.hunl_flop_discard(self._handle)
        self._pending = None

    def _snapshot_table(self, table):
        self._open()
        count = self._table_actions[table]
        arrays = [np.empty((self.buckets, count), dtype=np.float64) for _ in range(3)]
        visits = [np.empty(self.buckets, dtype=np.uint64) for _ in range(2)]
        self.library.hunl_flop_snapshot(self._handle, table,
                                      *[a.ctypes.data for a in arrays + visits])
        return dict(zip(('strategy', 'regrets', 'strategy_sum', 'regret_updates', 'average_updates'),
                        arrays + visits))

    def snapshot(self, node_id):
        return self._snapshot_table(self._node_tables[node_id])

    def strategy(self, node_id):
        return self.snapshot(node_id)['strategy']

    def counts(self, node_id):
        snapshot = self.snapshot(node_id)
        return {key: snapshot[key] for key in ('regret_updates', 'average_updates')}

    def continuation_snapshot(self, boundary, player):
        return self._snapshot_table(self._continuation_tables[boundary, player])

    def continuation_counts(self, boundary, player):
        snapshot = self.continuation_snapshot(boundary, player)
        return {key: snapshot[key] for key in ('regret_updates', 'average_updates')}

    def _support_table(self, table):
        """Importance-weight ESS clustered by sampled private deal.

        Repeated visits within one job count together. Correlation across
        stratified deals and iterations means this is a support diagnostic,
        not a confidence interval or convergence guarantee.
        """
        self._open()
        arrays = [np.empty(self.buckets, dtype=np.float64) for _ in range(4)]
        self.library.hunl_flop_support(self._handle, table, *[x.ctypes.data for x in arrays])
        result = dict(zip(('regret_weight', 'regret_weight2', 'average_weight', 'average_weight2'), arrays))
        for name in ('regret', 'average'):
            weight, squares = result[name + '_weight'], result[name + '_weight2']
            result[name + '_ess'] = np.divide(weight * weight, squares,
                out=np.zeros_like(weight), where=squares > 0)
        return result

    def support(self, node_id):
        return self._support_table(self._node_tables[node_id])

    def continuation_support(self, boundary, player):
        return self._support_table(self._continuation_tables[boundary, player])

    def diagnostics(self):
        if self._closed:
            return dict(self._saved_diagnostics)
        values = np.zeros(10, dtype=np.uint64)
        self.library.hunl_flop_stats(self._handle, values.ctypes.data)
        names = ('completed_minibatches', 'completed_private_deal_samples', 'continuation_evaluations',
                 'aborted_minibatches', 'peak_active_workers', 'native_tasks', 'planned_nodes',
                 'peak_memory_bytes', 'pending_minibatch', 'information_tables')
        return {**dict(zip(names, map(int, values))),
                'prepare_seconds': self._prepare_seconds, 'commit_seconds': self._commit_seconds,
                'solver_threads': self.threads, 'hand_buckets': self.buckets,
                'action_exploration': self.action_exploration,
                'count_semantics': 'regret/average updates are sampled visits, not convergence certificates'}

    def close(self):
        if getattr(self, '_closed', True):
            return
        if self._pending is not None:
            self.discard()
        self._saved_diagnostics = self.diagnostics()
        self.library.hunl_flop_destroy(self._handle)
        self._handle = None
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _payoffs(requests):
    """Deterministic adversarial matrix used only by the engineering certificate."""
    r = np.asarray(requests)
    return np.asarray([(.2 + .07 * int(s)) * ((int(a) - 1.5) * (int(b) - .4))
                       + (int(a) == int(b)) - .3 * int(b)
                       for s, _, a, b in r], dtype=np.float64)


def _verify_exploration_reference():
    """Independent equations for nested, nonuniform sampled-action proposals.

    Seat zero first chooses a terminal pot or a subtree with TWO seat-one
    decisions before bilateral hidden choices. The returned request trace
    identifies sampled public actions, so this reference does not share the
    C++ RNG or its traversal code. Both prefix weights and upstream return
    corrections are therefore exercised, including the current-node average.
    """
    nodes = [dict(player=0, actions=[0, 1], children=[1, 2]),
             dict(player=1, actions=[0, 1], children=[3, 4]),
             dict(kind='terminal', value=-.7),
             dict(player=1, actions=[0, 1], children=[5, 6]),
             dict(player=1, actions=[0, 1], children=[7, 8]),
             *[dict(kind='boundary', boundary=i) for i in range(4)]]
    policy = {0: np.asarray([.7, .3]), 1: np.asarray([.8, .2]),
              3: np.asarray([.6, .4]), 4: np.asarray([.3, .7])}
    priors = {node: np.tile(row, (2, 1)) for node, row in policy.items()}
    sampling = {node: np.asarray([.1, .9]) for node in policy}
    proposal = {node: .5 * row + .5 * sampling[node] for node, row in policy.items()}
    samples = np.asarray([[i % 2, (i // 2) % 2] for i in range(64)])
    weights = np.linspace(.2, 1.8, len(samples))
    expected = {}
    for node in policy:
        expected['public', node] = dict(regrets=np.zeros((2, 2)), strategy_sum=np.zeros((2, 2)),
                                       regret_updates=np.zeros(2), average_updates=np.zeros(2))
    for boundary in range(4):
        for player in (0, 1):
            expected[boundary, player] = dict(regrets=np.zeros((2, 4)), strategy_sum=np.zeros((2, 4)),
                                            regret_updates=np.zeros(2), average_updates=np.zeros(2))

    def update(key, bucket, kind, value, count=1):
        expected[key][kind][bucket] += value
        visits = 'regret_updates' if kind == 'regrets' else 'average_updates'
        expected[key][visits][bucket] += count

    with FlopSolver(nodes, priors, buckets=2, threads=1, action_exploration=.5,
                    public_proposal_priors=sampling) as serial, \
            FlopSolver(nodes, priors, buckets=2, threads=12, action_exploration=.5,
                       public_proposal_priors=sampling) as parallel:
        requests = serial.prepare(samples, weights, seeds=range(len(samples)))
        compare = parallel.prepare(samples, weights, seeds=range(len(samples)))
        if not np.array_equal(requests, compare):
            raise AssertionError('exploration traversal depends on thread count')
        payoffs = np.asarray([.3 * boundary + .2 * a - .17 * b + .4 * (a == b)
                              + .01 * sample * (a - 1)
                              for sample, boundary, a, b in requests])
        sampled_subtree = sampled_terminal = 0
        for sample, (bucket0, bucket1) in enumerate(samples):
            mask = requests[:, 0] == sample
            cells, outcomes = requests[mask], payoffs[mask]
            if len(cells) not in (4, 20):
                raise AssertionError('unexpected nested exploration trace')
            boundary = int(cells[0, 1])
            if not np.all(cells[:4, 1] == boundary) or not np.array_equal(cells[:4, 2], np.arange(4)):
                raise AssertionError('incorrect traverser expansion')
            first, second = divmod(boundary, 2)
            child = 3 + first
            outer_ratio = policy[1][first] / proposal[1][first]
            inner_ratio = policy[child][second] / proposal[child][second]
            prefix = outer_ratio * inner_ratio
            weight = weights[sample] / len(samples)
            root_values = np.asarray([prefix * outcomes[:4].mean(), -.7])
            update(('public', 0), bucket0, 'regrets',
                   weight * (root_values - policy[0] @ root_values))
            # The current average excludes its own sampled-action correction.
            update(('public', 1), bucket1, 'strategy_sum', weight * policy[1])
            update(('public', child), bucket1, 'strategy_sum', weight * outer_ratio * policy[child])
            update((boundary, 0), bucket0, 'regrets', weight * prefix *
                   (outcomes[:4] - outcomes[:4].mean()))
            update((boundary, 1), bucket1, 'strategy_sum',
                   np.full(4, weight * prefix), count=4)
            update(('public', 0), bucket0, 'strategy_sum', weight * policy[0])
            if len(cells) == 4:
                sampled_terminal += 1
                continue
            sampled_subtree += 1
            root_ratio = policy[0][0] / proposal[0][0]
            boundary_values = []
            for k in range(4):
                part = slice(4 + 4*k, 8 + 4*k)
                if not np.all(cells[part, 1] == k) or not np.array_equal(cells[part, 3], np.arange(4)):
                    raise AssertionError('incorrect second-seat traverser expansion')
                own = -outcomes[part]
                boundary_values.append(float(own.mean()))
                update((k, 1), bucket1, 'regrets', weight * root_ratio * (own - own.mean()))
                update((k, 0), bucket0, 'strategy_sum', np.full(4, weight * root_ratio * .25))
            public_values = []
            for first in (0, 1):
                child = 3 + first
                own = np.asarray(boundary_values[2*first:2*first+2])
                mean = float(policy[child] @ own)
                public_values.append(mean)
                update(('public', child), bucket1, 'regrets', weight * root_ratio * (own - mean))
            own = np.asarray(public_values)
            update(('public', 1), bucket1, 'regrets',
                   weight * root_ratio * (own - policy[1] @ own))
        if not sampled_subtree or not sampled_terminal:
            raise AssertionError('certificate failed to sample both root outcomes')
        if not serial.commit(payoffs) or not parallel.commit(payoffs):
            raise AssertionError('exploration batch failed to commit')
        for key, reference in expected.items():
            actual = (serial.snapshot(key[1]) if key[0] == 'public'
                      else serial.continuation_snapshot(*key))
            other = (parallel.snapshot(key[1]) if key[0] == 'public'
                     else parallel.continuation_snapshot(*key))
            for name, value in reference.items():
                if not np.allclose(actual[name], value, atol=1e-12, rtol=1e-12):
                    raise AssertionError(f'exploration Python reference disagrees at {key}/{name}')
                if not np.array_equal(actual[name], other[name]):
                    raise AssertionError('exploration learning depends on thread count')

    # After learning, hidden continuation targets are themselves nonuniform.
    # Reconstruct each player's sampled update from the requested cells without
    # leaking the first player's selected continuation into the second's table.
    with FlopSolver([dict(kind='boundary', boundary=0)], {}, buckets=1,
                    action_exploration=.5) as solver:
        pairs = np.zeros((32, 2), dtype=np.int32)
        initial = solver.prepare(pairs, np.ones(32), seeds=range(32))
        solver.commit(2. * initial[:, 2] - initial[:, 3])
        old = [solver.continuation_snapshot(0, p) for p in (0, 1)]
        policies = [np.maximum(0., item['regrets'][0]) for item in old]
        policies = [row / row.sum() if row.sum() else np.full(4, .25) for row in policies]
        proposals = [.5 * row + .125 for row in policies]
        expected_regret = [np.zeros(4), np.zeros(4)]
        expected_average = [np.zeros(4), np.zeros(4)]
        requests = solver.prepare(pairs, np.ones(32), seeds=range(100, 132))
        payoffs = _payoffs(requests)
        for sample in range(32):
            cells = requests[requests[:, 0] == sample]
            outcomes = payoffs[requests[:, 0] == sample]
            second_has_mass = (len(cells) >= 4 and len(set(cells[-4:, 2])) == 1
                               and np.array_equal(cells[-4:, 3], np.arange(4)))
            first_count = len(cells) - (4 if second_has_mass else 0)
            utilities = np.zeros(4)
            for cell, value in zip(cells[:first_count], outcomes[:first_count]):
                _, _, first, second = cell
                utilities[first] = policies[1][second] / proposals[1][second] * value
            expected_regret[0] += (utilities - policies[0] @ utilities) / 32.
            # This is linear averaging round two, hence the factor of two.
            expected_average[0] += 2. * policies[0] / 32.
            expected_average[1] += 8. * policies[1] / 32.
            if second_has_mass:
                first = cells[-1, 2]
                ratio = policies[0][first] / proposals[0][first]
                utility = -outcomes[-4:]
                expected_regret[1] += ratio * (utility - policies[1] @ utility) / 32.
        solver.commit(payoffs)
        for player in (0, 1):
            actual = solver.continuation_snapshot(0, player)
            if not np.allclose(actual['regrets'][0] - old[player]['regrets'][0],
                               expected_regret[player], atol=1e-11, rtol=1e-11):
                raise AssertionError('learned hidden-choice importance correction disagrees')
            if not np.allclose(actual['strategy_sum'][0] - old[player]['strategy_sum'][0],
                               expected_average[player], atol=1e-11, rtol=1e-11):
                raise AssertionError('learned hidden-choice average correction disagrees')

    # Sampling an impossible target action must not create fictitious support.
    nodes = [dict(player=1, actions=[0, 1], children=[1, 2]),
             dict(kind='terminal', value=0.), dict(kind='boundary', boundary=0)]
    with FlopSolver(nodes, {0: np.asarray([[1., 0.]])}, buckets=1, action_exploration=1.,
                    public_proposal_priors={0: [.01, .99]}) as solver:
        requests = solver.prepare(np.zeros((32, 2), dtype=np.int32), np.ones(32), seeds=range(32))
        if len(requests) != 32 * 4:
            raise AssertionError('zero-target action traversed descendants')
        solver.commit(_payoffs(requests))
        if solver.continuation_counts(0, 0)['regret_updates'][0] != 0 \
                or solver.continuation_counts(0, 1)['average_updates'][0] != 0:
            raise AssertionError('zero-target branch manufactured coverage')
    nodes = [dict(player=1, actions=[0, 1], children=[1, 2]),
             dict(player=1, actions=[0, 1], children=[3, 4]),
             dict(kind='terminal', value=0.), dict(kind='boundary', boundary=0),
             dict(kind='terminal', value=0.)]
    priors = {node: np.asarray([[1e-300, 1.]]) for node in (0, 1)}
    proposals = {node: [.99, .01] for node in (0, 1)}
    with FlopSolver(nodes, priors, buckets=1, action_exploration=1.,
                    public_proposal_priors=proposals) as solver:
        requests = solver.prepare(np.zeros((32, 2), dtype=np.int32), np.ones(32), seeds=range(32))
        solver.commit(_payoffs(requests))
        if solver.continuation_counts(0, 0)['regret_updates'][0] != 0 \
                or solver.continuation_counts(0, 1)['average_updates'][0] != 0:
            raise AssertionError('underflowed zero-weight branch manufactured coverage')
    return {'nested_public_exploration_python_reference': True,
            'exploration_upstream_values_and_prefix_average_weights': True,
            'nonuniform_public_proposal_thread_identity': True,
            'learned_hidden_choice_exploration_python_reference': True,
            'underflowed_update_weights_do_not_manufacture_coverage': True,
            'zero_target_actions_do_not_manufacture_coverage': True}


def verify_backend():
    """Small deterministic startup certificate, not a poker-strength evaluation.

    The Python reference independently calculates regret and SIMPLE average
    updates from sampled action traces for a bilateral matrix game. Exact card
    conflicts must additionally be checked by the poker root/rollout adapter.
    """
    checks = {}
    metadata = warmup_compiled()
    try:
        nodes = [{'kind': 'boundary', 'boundary': 7}]
        samples = np.asarray([[0, 1], [1, 0], [1, 1]], dtype=np.int32)
        weights = np.asarray([.5, 1.5, 2.])
        with FlopSolver(nodes, {}, buckets=2, threads=1, seed=0) as serial, \
                FlopSolver(nodes, {}, buckets=2, threads=12, seed=0) as parallel:
            requests = serial.prepare(samples, weights, seeds=[0, 1, 2])
            other = parallel.prepare(samples, weights, seeds=[0, 1, 2])
            if not np.array_equal(requests, other):
                raise AssertionError('thread count changed sampled traversal')
            payoffs = _payoffs(requests)
            expected_regret = [np.zeros((2, 4)), np.zeros((2, 4))]
            expected_average = [np.zeros((2, 4)), np.zeros((2, 4))]
            expected_visits = [np.zeros(2, dtype=np.uint64), np.zeros(2, dtype=np.uint64)]
            for sample, (first, second) in enumerate(samples):
                cells = requests[requests[:, 0] == sample]
                values = payoffs[requests[:, 0] == sample]
                # Seat zero expands its four choices, sampling seat one's hidden
                # choice on each branch; seat one samples zero and expands four.
                if len(cells) != 8 or not np.array_equal(cells[:4, 2], np.arange(4)) \
                        or not np.array_equal(cells[4:, 3], np.arange(4)) \
                        or len(set(cells[4:, 2])) != 1:
                    raise AssertionError('incorrect bilateral external-sampling structure')
                factor = weights[sample] / len(samples)
                expected_regret[0][first] += factor * (values[:4] - values[:4].mean())
                expected_regret[1][second] += factor * (-values[4:] + values[4:].mean())
                expected_average[0][first] += factor * .25
                expected_average[1][second] += factor  # four visits to ONE hidden infoset
                expected_visits[0][first] += 1
                expected_visits[1][second] += 1
            if not serial.commit(payoffs) or not parallel.commit(payoffs):
                raise AssertionError('unbounded finite batch did not complete')
            for player in (0, 1):
                actual = serial.continuation_snapshot(7, player)
                comparison = parallel.continuation_snapshot(7, player)
                if not np.allclose(actual['regrets'], expected_regret[player], atol=1e-12, rtol=1e-12):
                    raise AssertionError('native regrets disagree with independent Python equations')
                if not np.allclose(actual['strategy_sum'], expected_average[player], atol=1e-12, rtol=1e-12):
                    raise AssertionError('native averages disagree with independent Python equations')
                if not np.array_equal(actual['regret_updates'], expected_visits[player]):
                    raise AssertionError('sample visits were miscounted')
                for key in actual:
                    if not np.array_equal(actual[key], comparison[key]):
                        raise AssertionError('thread count changed native learning')
            checks['python_reference_both_seats_and_importance_weights'] = True
            checks['hidden_opponent_choice_not_in_information_set'] = True
            checks['one_vs_twelve_thread_identity'] = True
            before = serial.continuation_snapshot(7, 0)
            requested = serial.prepare(samples, weights, seeds=[3, 4, 5])
            if serial.commit(_payoffs(requested), deadline=time.monotonic() - 1):
                raise AssertionError('expired minibatch committed')
            after = serial.continuation_snapshot(7, 0)
            if not all(np.array_equal(before[key], after[key]) for key in before):
                raise AssertionError('cancelled minibatch changed committed tables')
            if serial.diagnostics()['completed_minibatches'] != 1:
                raise AssertionError('parallel samples were counted as sequential rounds')
            checks['atomic_deadline_and_honest_minibatch_counting'] = True
            checks['finite_normalized_strategies'] = all(
                np.isfinite(serial.continuation_snapshot(7, p)['strategy']).all()
                and np.allclose(serial.continuation_snapshot(7, p)['strategy'].sum(axis=1), 1.)
                for p in (0, 1))
        checks.update(_verify_exploration_reference())
        return {'status': 'VERIFIED', **metadata, 'checks': checks,
                'adapter_checks_required': ['exact private-card conflict exclusion',
                    'joint target/proposal sampling weights', 'rollout payoff reference quality']}
    except Exception as error:
        return {'status': 'FAILED', **metadata, 'checks': checks,
                'error': f'{type(error).__name__}: {error}'}
