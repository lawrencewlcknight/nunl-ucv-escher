"""Branch-specific sampling support and recent-policy stability admission.

These diagnostics are deliberately not an exploitability certificate. The
reference reach profile mixes blueprint and learned strategies equally so a
poorly explored branch cannot disappear merely because search avoids it.
"""
from __future__ import annotations

import math
import numpy as np

from .advanced_search import _marginal
from .flop_rollouts import check
from .modicum import HAND_ARRAY


def strategy_snapshot(solver, tree):
    result = {}
    for index, node in enumerate(tree.nodes):
        if node['kind'] == 'decision':
            result['node', index] = solver.strategy(index)
        elif node['kind'] == 'boundary':
            for player in (0, 1):
                result['boundary', node['boundary'], player] = solver.continuation_snapshot(
                    node['boundary'], player)['strategy']
    return result


def stability_rows(history, current, key, window=3):
    """Worst per-bucket TV change over spaced snapshots, plus final changes."""
    if len(history) < window + 1:
        return np.ones(len(current[key])), False
    rows = [item[key] for item in list(history)[-window-1:]] + [current[key]]
    changes = [.5 * np.abs(b - a).sum(axis=1) for a, b in zip(rows, rows[1:])]
    return np.maximum.reduce(changes), True


def joint_mass(reach):
    other = reach[1]
    by_card = np.bincount(HAND_ARRAY.ravel(), weights=np.repeat(other, 2), minlength=52)
    compatible = np.maximum(0., other.sum() - by_card[HAND_ARRAY[:, 0]] -
                            by_card[HAND_ARRAY[:, 1]] + other)
    return float(reach[0] @ compatible)


def branch_certificate(solver, tree, reach, config, history, *, deadline=math.inf):
    """Require support separately at EVERY consequential public information set.

    Bucket masses are conditioned on that public branch and exact private-card
    compatibility. A strongly supported sibling cannot rescue a weak branch.
    ESS excludes deterministic iteration weights and clusters correlated visits
    within a sampled deal. It is a diagnostic, not independent sample count.
    """
    current = strategy_snapshot(solver, tree)
    root_reach = np.asarray(reach, dtype=float).copy()
    valid = tree.labels >= 0
    root_reach[:, ~valid] = 0.
    denominator = joint_mass(root_reach)
    if denominator <= 0:
        raise ValueError('No compatible root mass for admission')
    records = []
    root_support = root_counts = root_tv = None

    def assess(key, actor, conditional, probability, counts, support):
        nonlocal root_support, root_counts, root_tv
        marginal = _marginal(conditional, actor)
        bucket_mass = np.bincount(tree.labels[valid], weights=marginal[valid],
                                  minlength=config.early_buckets)
        updates = np.minimum(counts['regret_updates'], counts['average_updates'])
        ess = np.minimum(support['regret_ess'], support['average_ess'])
        mature = (updates >= config.early_min_updates) & (ess >= config.flop_branch_min_ess)
        covered = float(bucket_mass @ mature)
        tv, ready = stability_rows(history, current, key, config.flop_stability_window)
        weighted_tv = float(bucket_mass @ tv)
        records.append(dict(key=list(key), actor=actor, reach_probability=probability,
            supported_mass=covered, weighted_ess=float(bucket_mass @ ess),
            strategy_tv=weighted_tv, stability_ready=ready))
        if key == ('node', 0):
            root_support, root_counts, root_tv = ess, updates, tv

    def visit(index, conditional):
        check(deadline)
        probability = joint_mass(conditional) / denominator
        if probability <= 0 or (index != 0 and probability < config.flop_branch_min_reach):
            return
        node = tree.nodes[index]
        if node['kind'] == 'decision':
            actor = node['player']
            assess(('node', index), actor, conditional, probability,
                   solver.counts(index), solver.support(index))
            profile = .5 * tree.priors[index] + .5 * current['node', index]
            for action, child in enumerate(node['children']):
                child_reach = conditional.copy()
                child_reach[actor, valid] *= profile[tree.labels[valid], action]
                visit(child, child_reach)
        elif node['kind'] == 'boundary':
            for actor in (0, 1):
                boundary = node['boundary']
                assess(('boundary', boundary, actor), actor, conditional, probability,
                       solver.continuation_counts(boundary, actor),
                       solver.continuation_support(boundary, actor))

    visit(0, root_reach)
    support_ok = bool(records) and all(r['supported_mass'] >= config.flop_branch_min_coverage for r in records)
    stability_ok = bool(records) and all(r['stability_ready'] and
        r['strategy_tv'] <= config.flop_stability_tolerance for r in records)
    return dict(branches=records, support_passed=support_ok, stability_passed=stability_ok,
        coverage_min=min((r['supported_mass'] for r in records), default=0.),
        ess_min=min((r['weighted_ess'] for r in records), default=0.),
        tv_max=max((r['strategy_tv'] for r in records), default=1.),
        root_ess=root_support, root_updates=root_counts, root_tv=root_tv,
        current=current)
