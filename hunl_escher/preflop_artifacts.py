"""Frozen preflop priors and exact-card continuation estimates.

Cached values are not counted as independent rollouts. During live solving a
randomized residual correction preserves the fresh rollout expectation even
if a cached mean is inaccurate. No cache key drops relative suits/blockers.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import numpy as np

REVISION = 1
POLICY_SHA256 = "7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def public_key(history):
    return json.dumps(list(history), separators=(',', ':'))


def cell_descriptor(state, path, choices):
    cards = tuple(map(int, state._cards))
    if len(cards) != 4 or len(set(cards)) != 4:
        raise ValueError('Preflop cache needs four exact blocker-compatible cards')
    # Order within one seat does not change its information; seat labels do.
    cards = (*sorted(cards[:2]), *sorted(cards[2:]))
    return dict(cards=list(cards), history=list(state.decision_view().public_history),
                path=list(path), choices=list(map(int, choices)))


def cell_key(descriptor):
    return json.dumps(descriptor, sort_keys=True, separators=(',', ':'))


def corrected_payoff(mean, fresh, probability, selected):
    """Conditional expectation is E[fresh], without assuming mean is correct."""
    if not math.isfinite(mean) or not math.isfinite(probability) or not 0 < probability <= 1:
        raise ValueError('Invalid residual-correction parameters')
    if selected and (fresh is None or not math.isfinite(fresh)):
        raise ValueError('Selected residual requires a complete finite payoff')
    return mean + (fresh-mean)/probability if selected else mean


def normalized_reach(reach):
    values = np.asarray(reach, dtype=float)
    if values.shape != (2, 1326) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Expected both exact-combo reach vectors')
    totals = values.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError('Both reaches need positive mass')
    return values / totals


def validate_solution(solution):
    if not isinstance(solution, dict) or solution.get('revision') != REVISION:
        raise ValueError('Unknown prepared solution')
    normalized_reach(solution['reach'])
    cert = solution['certificate']
    if any(not math.isfinite(cert.get(key, math.nan)) for key in
           ('coverage_min', 'ess_min', 'tv_max')):
        raise ValueError('Nonfinite prepared certificate')
    if (cert.get('support_passed') is not True or cert.get('stability_passed') is not True
            or not .7 <= cert['coverage_min'] <= 1. + 1e-10 or cert['ess_min'] < 0
            or not 0 <= cert['tv_max'] <= .12
            or type(solution.get('completed_batches')) is not int or solution['completed_batches'] < 16):
        raise ValueError('Unqualified prepared solution')
    for branch in cert.get('branches', []):
        if (not math.isfinite(branch['supported_mass']) or not math.isfinite(branch['strategy_tv'])
                or not .7 <= branch['supported_mass'] <= 1. + 1e-10 or not 0 <= branch['strategy_tv'] <= .12
                or branch.get('stability_ready') is not True):
            raise ValueError('Unqualified prepared branch')
    if not cert.get('branches'):
        raise ValueError('Prepared branch evidence is missing')
    for key in ('root_updates', 'root_ess', 'root_tv'):
        values = np.asarray(solution[key], dtype=float)
        if values.shape != (169,) or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError('Invalid prepared root evidence')
    values = np.asarray(solution['strategy'], dtype=float)
    if (values.shape != (169, len(solution['actions'])) or not np.isfinite(values).all()
            or np.any(values < 0) or not np.allclose(values.sum(axis=1), 1., rtol=0., atol=1e-10)):
        raise ValueError('Invalid prepared root strategy')
    actions, legal = solution['actions'], solution['legal_actions']
    if (solution['actor'] not in (0, 1) or not actions
            or len(set(actions)) != len(actions) or len(set(legal)) != len(legal)
            or not all(type(a) is int and a >= 0 for a in [*actions, *legal])
            or not set(actions) <= set(legal)):
        raise ValueError('Invalid prepared public action set')
    return solution


def artifact_manifest(directory):
    root = Path(directory)
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest.get('revision') != REVISION or manifest.get('status') != 'PASS':
        raise ValueError('Preflop preparation did not pass')
    if set(manifest.get('files', {})) != {'priors.json', 'payoffs.json', 'validation.json'}:
        raise ValueError('Unexpected preflop artifact files')
    for name, expected in manifest['files'].items():
        path = root / name
        if path.is_symlink() or digest(path) != expected:
            raise ValueError('Preflop artifact changed: ' + name)
    return manifest


class FrozenArtifacts:
    def __init__(self, directory):
        self.directory = str(Path(directory).resolve())
        self.manifest = artifact_manifest(directory)
        self.priors = json.loads((Path(directory) / 'priors.json').read_text())
        self.payoffs = json.loads((Path(directory) / 'payoffs.json').read_text())
        self.manifest_sha256 = digest(Path(directory) / 'manifest.json')
        for row in self.priors.values():
            if 'certified_solution' in row:
                validate_solution(row['certified_solution'])
        for key, row in self.payoffs.items():
            if (cell_key(row['descriptor']) != key or row['samples'] < 2
                    or not math.isfinite(row['mean_bb']) or not math.isfinite(row['se_bb'])
                    or row['se_bb'] < 0):
                raise ValueError('Invalid frozen continuation estimate')

    def matching_solution(self, view, reach):
        row = self.priors.get(public_key(view.public_history), {})
        solution = row.get('certified_solution')
        if solution is None:
            return None
        legal = [i for i, yes in enumerate(view.legal_mask) if yes]
        if (solution['actor'] != view.actor or solution['legal_actions'] != legal
                or not np.allclose(normalized_reach(reach), normalized_reach(solution['reach']), rtol=0., atol=1e-12)):
            return None
        return solution

    def initialize(self, tree, public, *, weight):
        """Warm only strategy priors; never transfer visits, regrets or ESS."""
        used = 0
        def visit(index, state):
            nonlocal used
            node = tree.nodes[index]
            if node['kind'] != 'decision':
                return
            row = self.priors.get(public_key(state.decision_view().public_history))
            if row is not None and row['actions'] == node['actions']:
                values = np.asarray(row['strategy'], dtype=float)
                if (values.shape != tree.priors[index].shape or not np.isfinite(values).all()
                        or np.any(values < 0) or not np.allclose(values.sum(axis=1), 1., atol=1e-10)):
                    raise ValueError('Invalid frozen warm-start strategy')
                tree.priors[index] = np.ascontiguousarray(
                    (1.-weight) * tree.priors[index] + weight * values)
                used += 1
            for action, child in zip(node['actions'], node['children']):
                visit(child, state.child(action))
        visit(0, public)
        return used


class DebiasedContinuations:
    """m + Bernoulli(q)/q * (X-m), conditionally unbiased for every fixed m.

    The residual coin uses a distinct seed and fresh minibatch nonce. Repeated
    requests for one payoff within a batch share the coin and fresh rollout.
    Cache-only updates do not increment fresh-sample diagnostics. The control
    mean and residual estimates retain all exact cards, public actions and both
    hidden continuation choices. No match observations update frozen artifacts.
    """
    def __init__(self, evaluator, artifacts, config, *, seed):
        self.evaluator, self.artifacts, self.config, self.seed = evaluator, artifacts, config, seed
        self.cache_hits = self.cache_misses = self.residual_checks = self.cache_only_requests = 0
        self.last_estimates = {}

    def evaluate(self, samples, requests, *, nonce):
        requests = np.asarray(requests)
        if requests.ndim != 2 or requests.shape[1] != 4 or requests.dtype.kind not in 'iu':
            raise ValueError('Expected integer sample/boundary/seat-choice requests')
        unique = list(dict.fromkeys(map(tuple, requests.tolist())))
        work, records = [], {}
        for request in unique:
            sample, boundary, c0, c1 = request
            if not 0 <= sample < len(samples) or boundary not in self.evaluator.tree.boundaries or c0 not in range(4) or c1 not in range(4):
                raise ValueError('Invalid continuation request')
            desc = cell_descriptor(samples[sample], self.evaluator.tree.boundaries[boundary], (c0, c1))
            key = cell_key(desc)
            cached = self.artifacts.payoffs.get(key)
            qualified = cached and cached['samples'] >= self.config.preflop_cache_min_samples and cached['se_bb'] <= self.config.preflop_cache_max_se_bb
            q = self.config.preflop_cache_audit_fraction if qualified else 1.
            mean = cached['mean_bb'] if qualified else 0.
            u = int.from_bytes(hashlib.blake2b(repr((self.seed, nonce, key, 'residual')).encode(), digest_size=8).digest(), 'little') / 2**64
            include = u < q
            records[request] = (mean, q, include)
            if qualified:
                self.cache_hits += 1
                self.residual_checks += int(include)
                self.cache_only_requests += int(not include)
            else:
                self.cache_misses += 1
            if include:
                work.append(request)
        fresh = self.evaluator.evaluate(samples, np.asarray(work, dtype=np.int64).reshape((-1, 4)), nonce=nonce) if work else []
        values = dict(zip(work, fresh))
        result = {key: corrected_payoff(mean, float(values[key]) if include else None, q, include)
                  for key, (mean, q, include) in records.items()}
        self.last_estimates = dict(self.evaluator.last_estimates) if work else {}
        return np.asarray([result[tuple(key)] for key in requests.tolist()])

    def diagnostics(self):
        return dict(cache_hits=self.cache_hits, cache_misses=self.cache_misses,
                    cache_residual_checks=self.residual_checks, cache_only_requests=self.cache_only_requests)


class PreparationCells:
    """Deterministic hash-selected descriptors; selection never uses outcomes."""
    def __init__(self, capacity=256):
        self.capacity, self.rows = capacity, {}

    def observe(self, samples, tree, requests):
        for sample, boundary, c0, c1 in set(map(tuple, np.asarray(requests).tolist())):
            desc = cell_descriptor(samples[sample], tree.boundaries[boundary], (c0, c1))
            key = cell_key(desc)
            rank = hashlib.sha256(key.encode()).hexdigest()
            if len(self.rows) < self.capacity or rank < max(self.rows):
                self.rows[rank] = desc
                if len(self.rows) > self.capacity:
                    del self.rows[max(self.rows)]


def policy_snapshots(tree, solver, public):
    rows = {}
    def visit(index, state):
        node = tree.nodes[index]
        if node['kind'] != 'decision':
            return
        counts = solver.counts(index)
        rows[public_key(state.decision_view().public_history)] = dict(
            actions=node['actions'], strategy=solver.strategy(index).tolist(),
            preparation_updates=int(np.minimum(counts['regret_updates'], counts['average_updates']).sum()))
        for action, child in zip(node['actions'], node['children']):
            visit(child, state.child(action))
    visit(0, public)
    return rows
