"""Public flop trees and fresh, coupled, batched continuation samples.

Only hypothetical, blocker-compatible hands enter this module. Continuation
payoffs are direct frozen-blueprint rollouts, not a learned value model and
not an estimate of subsequently re-solving with the late-street agent.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import math
import random
import time

import numpy as np

from .advanced_search import _bias, _marginal
from .game import STACK_CHIPS
from .modicum import HANDS, HAND_ARRAY, draw, normalise
from .search_cfr import SearchBudgetExpired


def check(deadline):
    if time.monotonic() >= deadline:
        raise SearchBudgetExpired()


@dataclass
class FlopTree:
    nodes: list
    priors: dict
    boundaries: dict
    response_nodes: list
    labels: np.ndarray
    marginals: tuple


def build_tree(public, oracle, reach, labels, root_blueprint, *, deadline,
               buckets=128, max_raises=2, max_nodes=1024):
    """Keep the entire current round; no arbitrary action-depth leaf cutoff."""
    if public.is_terminal() or public.is_chance_node() or len(public._cards) != 7:
        raise ValueError('A flop decision is required')
    nodes, priors, boundaries, response_nodes = [], {}, {}, []
    marginals = tuple(_marginal(reach, actor) for actor in (0, 1))
    indices = np.flatnonzero(labels >= 0)
    root_actor = public.current_player()

    def visit(state, path, raises, opponent_seen=False):
        check(deadline)
        if len(nodes) >= max_nodes:
            raise ValueError('Flop public tree exceeded its structural guard')
        node_id = len(nodes)
        nodes.append(None)
        if state.is_terminal():
            nodes[node_id] = dict(kind='terminal', value=float(state.returns()[0]) / 100.)
        elif state.is_chance_node():
            boundary = len(boundaries)
            boundaries[boundary] = tuple(path)
            # All-ins have no strategic choices remaining; sample the actual
            # remaining board to showdown, without inventing continuation moves.
            kind = 'rollout' if state._spent() == (STACK_CHIPS, STACK_CHIPS) else 'boundary'
            nodes[node_id] = dict(kind=kind, boundary=boundary)
        else:
            view = state.decision_view()
            actions = [a for a in state.legal_actions() if view.native_actions[a] in (0, 1)
                       or (raises < max_raises and view.action_menu[a] in ('half_pot', 'pot', 'all_in'))]
            if not actions:
                raise ValueError('Empty flop action abstraction')
            if view.actor != root_actor and not opponent_seen:
                response_nodes.append(node_id)
            policies = ([root_blueprint[int(i)] for i in indices] if not path else
                        oracle.many([replace(view, hole_cards=HANDS[i]) for i in indices]))
            matrix = np.asarray([[row.get(a, 0.) for a in actions] for row in policies])
            weights = marginals[view.actor][indices]
            prior = np.zeros((buckets, len(actions)))
            for bucket in range(buckets):
                mask = labels[indices] == bucket
                if not mask.any():
                    prior[bucket] = 1. / len(actions)
                    continue
                w = weights[mask]
                w = w / w.sum() if w.sum() else np.full(len(w), 1. / len(w))
                values = w @ matrix[mask]
                # A restricted prior can have zero mass when the blueprint
                # exclusively selects an omitted action. Uniform is explicit.
                prior[bucket] = values / values.sum() if values.sum() else 1. / len(actions)
            priors[node_id] = np.ascontiguousarray(prior)
            children = [visit(state.child(a), (*path, a), raises + int(view.native_actions[a] >= 2),
                              opponent_seen or view.actor != root_actor) for a in actions]
            nodes[node_id] = dict(kind='decision', player=view.actor, actions=actions, children=children)
        return node_id

    visit(public, (), 0)
    check(deadline)
    return FlopTree(nodes, priors, boundaries, response_nodes, labels, marginals)


class BatchedContinuations:
    """Both-seat choice payoffs with common decks and per-seat action uniforms.

    Fresh sample nonces prevent reusing a fixed noisy payoff game. Repeated
    requests *within the same minibatch* share samples, including both CFR
    traversals. Each choice pair still has its correct marginal rollout law.
    """
    def __init__(self, oracle, tree, *, seed, repetitions=2, deadline=math.inf,
                 uncertainty_stride=0):
        if type(repetitions) is not int or repetitions < 1:
            raise ValueError('Positive rollout repetitions required')
        if type(uncertainty_stride) is not int or uncertainty_stride < 0:
            raise ValueError('Uncertainty stride must be a nonnegative integer')
        self.oracle, self.tree, self.seed = oracle, tree, seed
        self.repetitions, self.deadline = repetitions, deadline
        self.uncertainty_stride = uncertainty_stride
        self.rollouts = self.inference_batches = self.unique_requests = 0
        self.mcse_sum = self.mcse_squared_sum = 0.
        self.mcse_count = 0
        self.last_estimates = {}

    def evaluate(self, samples, requests, *, nonce):
        requests = np.asarray(requests, dtype=np.int64)
        if requests.ndim != 2 or requests.shape[1] != 4:
            raise ValueError('Expected sample/boundary/seat0-choice/seat1-choice requests')
        keys = list(dict.fromkeys(map(tuple, requests.tolist())))
        if not keys:
            return np.zeros(0)
        worlds, decks, rngs, choices, groups = [], [], [], [], []
        boundary_cache, expected_counts = {}, []
        for group, (sample, boundary, c0, c1) in enumerate(keys):
            check(self.deadline)
            if not 0 <= sample < len(samples) or boundary not in self.tree.boundaries:
                raise ValueError('Unknown rollout sample or boundary')
            if c0 not in range(4) or c1 not in range(4):
                raise ValueError('Unknown continuation choice')
            cache_key = sample, boundary
            if cache_key not in boundary_cache:
                current = samples[sample].clone()
                for action in self.tree.boundaries[boundary]:
                    current.apply_action(action)
                if not current.is_chance_node():
                    raise ValueError('Flop continuation must begin at public chance')
                if len(set(current._cards)) != len(current._cards):
                    raise ValueError('Incompatible private or public cards')
                boundary_cache[cache_key] = current
            current = boundary_cache[cache_key]
            identity = self.seed, nonce, sample, boundary, current._cards
            seed = int.from_bytes(hashlib.blake2b(repr(identity).encode(), digest_size=8).digest(), 'little')
            remaining = [c for c in range(52) if c not in current._cards]
            audit = 0
            if self.repetitions == 1 and self.uncertainty_stride:
                audit_seed = int.from_bytes(hashlib.blake2b(
                    repr((identity, 'uncertainty', c0, c1)).encode(), digest_size=8).digest(), 'little')
                audit = int(audit_seed % self.uncertainty_stride == 0)
            expected_counts.append(self.repetitions + audit)
            for repetition, child in enumerate(np.random.SeedSequence(seed).spawn(self.repetitions + audit)):
                streams = child.spawn(3)
                worlds.append(current.clone())
                decks.append(iter(map(int, np.random.default_rng(streams[0]).permutation(remaining))))
                rngs.append([random.Random(int(s.generate_state(1, dtype=np.uint64)[0])) for s in streams[1:]])
                choices.append((c0, c1))
                groups.append((group, repetition))
        results = [[None] * count for count in expected_counts]
        for _ in range(samples[0].get_game().max_game_length() + 16):
            check(self.deadline)
            live, views = [], []
            for i, state in enumerate(worlds):
                if state is None:
                    continue
                while not state.is_terminal() and state.is_chance_node():
                    state.apply_action(next(decks[i]))
                if state.is_terminal():
                    values = state.returns()
                    if not math.isfinite(values[0]) or abs(sum(values)) > 1e-8:
                        raise ValueError('Invalid continuation settlement')
                    group, repetition = groups[i]
                    # Store by original draw, not finishing order. Otherwise
                    # a diagnostic extra draw could bias the primary payoff
                    # toward shorter trajectories.
                    results[group][repetition] = float(values[0]) / 100.
                    worlds[i] = None
                else:
                    live.append(i)
                    views.append(state.decision_view())
            if not live:
                break
            policies = self.oracle.many(views)
            self.inference_batches += 1
            for i, view, policy in zip(live, views, policies):
                biased = _bias(policy, view.native_actions, choices[i][view.actor])
                worlds[i].apply_action(draw(rngs[i][view.actor], biased))
        else:
            raise RuntimeError('Continuation exceeded engine hand-length bound')
        check(self.deadline)
        if any(any(v is None for v in values) for values in results):
            raise RuntimeError('Incomplete rollout sample')
        # Additional uncertainty draws never enter the played payoff estimate.
        means = {key: float(np.mean(values[:self.repetitions])) for key, values in zip(keys, results)}
        self.last_estimates = {key: dict(mean_bb=means[key], samples=self.repetitions,
            audit_samples=len(values)-self.repetitions,
            variance_of_mean_bb2=float(np.var(values, ddof=1) / self.repetitions) if len(values) > 1 else None)
            for key, values in zip(keys, results)}
        audited = [values for values in results if len(values) > 1]
        if audited:
            mcse = np.asarray([np.std(values, ddof=1) / math.sqrt(self.repetitions) for values in audited])
            self.mcse_sum += float(mcse.sum())
            self.mcse_squared_sum += float(mcse @ mcse)
            self.mcse_count += len(mcse)
        self.rollouts += sum(expected_counts)
        self.unique_requests += len(keys)
        return np.asarray([means[tuple(key)] for key in requests.tolist()])
