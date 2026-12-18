"""Independent certificates for the preflop rollout law and native interface.

These certify implementation invariants, not poker strength or fidelity of a
P368-biased rollout portfolio to the full combined postflop search agent.
"""
from __future__ import annotations

from dataclasses import replace
import math
import random
import time

import numpy as np

from .advanced_search import hand_buckets
from .modicum import HANDS
from .preflop_rollouts import (
    ContinuationWorkerPool, PreflopContinuations, build_tree, rollout_randomness,
)
from .search_cfr import SearchBudgetExpired


def fixed_position(game, holes=(48, 49, 0, 1), actions=()):
    """A root assembled only from an explicit hypothetical deal/public path."""
    state = game.new_initial_state()
    if len(holes) != 4 or len(set(holes)) != 4:
        raise ValueError("Expected a blocker-compatible private deal")
    for card in holes:
        state.apply_action(int(card))
    for action in actions:
        state.apply_action(int(action))
    if state.is_terminal() or state.is_chance_node() or len(state._cards) != 4:
        raise ValueError("Expected a live preflop decision")
    return state


def independent_scalar_payoffs(oracle, tree, samples, requests, *, seed, nonce,
                               repetitions=2, deadline=math.inf):
    """Sequential reference without the pool's reconstruction or action sampler.

    Uses the declared deck law but clones the supplied root and directly applies
    each public path, instead of reconstructing worker state from history. Both
    players' policies use only their own DecisionView. Additional audit draws do
    not enter this primary-payoff comparison.
    """
    results = []
    for sample, boundary, choice0, choice1 in np.asarray(requests):
        state = samples[int(sample)].clone()
        for action in tree.boundaries[int(boundary)]:
            state.apply_action(action)
        if not state.is_chance_node() or len(state._cards) != 4:
            raise AssertionError("Reference did not reach public flop chance")
        values = []
        for deck, action_seeds in rollout_randomness(state._cards, seed=seed, nonce=nonce,
                sample=int(sample), boundary=int(boundary), repetitions=repetitions):
            current, cards = state.clone(), iter(deck)
            rngs = tuple(random.Random(value) for value in action_seeds)
            for _ in range(current.get_game().max_game_length() + 16):
                if time.monotonic() >= deadline:
                    raise SearchBudgetExpired("Preflop scalar validation deadline")
                if current.is_terminal():
                    values.append(float(current.returns()[0]) / 100.)
                    break
                if current.is_chance_node():
                    current.apply_action(next(cards))
                    continue
                view = current.decision_view()
                policy = oracle.many([view])[0]
                choice = (int(choice0), int(choice1))[view.actor]
                row = {}
                for action, probability in policy.items():
                    native = view.native_actions[action]
                    boost = ((choice == 1 and native == 0) or
                             (choice == 2 and native == 1) or
                             (choice == 3 and native >= 2))
                    row[action] = probability * (5. if boost else 1.)
                mass = math.fsum(row.values())
                residual = rngs[view.actor].random()
                selected = None
                for action, probability in row.items():
                    if probability > 0:
                        selected = action
                    residual -= probability / mass
                    if residual < 0:
                        break
                if selected is None:
                    raise AssertionError("Reference received an empty policy")
                current.apply_action(selected)
            else:
                raise AssertionError("Reference exceeded the hand-length guard")
        results.append(float(np.mean(values)))
    return np.asarray(results)


def verify_native_preflop_choices(*, deadline=math.inf):
    """169 own-hand classes and both hidden choices obey native thread parity."""
    from .flop_solver import FlopSolver
    nodes = [dict(player=0, actions=[1, 4], children=[1, 2]),
             dict(kind='boundary', boundary=0), dict(kind='boundary', boundary=1)]
    row = np.asarray([.7, .3])
    priors = {0: np.tile(row, (169, 1))}
    pairs = np.asarray([[i, (i * 71 + 11) % 169] for i in range(169)], dtype=np.int32)
    weights = np.linspace(.3, 1.7, len(pairs))
    with FlopSolver(nodes, priors, buckets=169, threads=1, seed=31,
                    public_blueprint_floor=.5) as first, \
            FlopSolver(nodes, priors, buckets=169, threads=2, seed=31,
                       public_blueprint_floor=.5) as second:
        for iteration in range(3):
            if time.monotonic() >= deadline:
                raise SearchBudgetExpired("Native preflop validation deadline")
            seeds = np.arange(169, dtype=np.uint64) + iteration * 1000
            left = first.prepare(pairs, weights, seeds=seeds)
            right = second.prepare(pairs, weights, seeds=seeds)
            if not np.array_equal(left, right):
                raise AssertionError("Preflop requests depend on native thread count")
            values = np.asarray([.7 * boundary + a - .9 * b + .3 * (a == b)
                                 + .002 * sample for sample, boundary, a, b in left])
            if not first.commit(values) or not second.commit(values):
                raise AssertionError("Native preflop validation did not commit")
        tables = [(first.snapshot(0), second.snapshot(0))]
        for boundary in (0, 1):
            for player in (0, 1):
                tables.append((first.continuation_snapshot(boundary, player),
                               second.continuation_snapshot(boundary, player)))
        for left, right in tables:
            if not all(np.array_equal(left[key], right[key]) for key in left):
                raise AssertionError("Native 169-class policies depend on thread count")
        if first.continuation_snapshot(0, 0)['strategy'].shape != (169, 4):
            raise AssertionError("Preflop hidden choices lost private-hand conditioning")
    return True


def verify_preflop_continuations(oracle, game, *, workers=2, seed=7319,
                                 deadline=math.inf):
    """Finite production gate: exact scalar/parallel payoff and lifecycle checks.

    The caller supplies an information-respecting frozen oracle. This function
    owns and stops its temporary pool; it does not touch either gameplay pool.
    """
    pool = ContinuationWorkerPool(workers)
    checks, records = {}, []
    started = time.monotonic()
    try:
        labels = hand_buckets(())
        if set(map(int, labels)) != set(range(169)) or len(labels) != 1326:
            raise AssertionError("Preflop abstraction does not retain 169 classes")
        checks['169_classes_and_1326_exact_combinations'] = True
        first = fixed_position(game)
        second = fixed_position(game, (2, 3, 44, 45))
        roots = [first, second]
        view = first.decision_view()
        rows = oracle.many([replace(view, hole_cards=hand) for hand in HANDS])
        prior = dict(enumerate(rows))
        tree = build_tree(first, oracle, np.ones((2, len(HANDS))), labels, prior,
                          deadline=deadline)
        boundaries = [next(node['boundary'] for node in tree.nodes if node['kind'] == kind)
                      for kind in ('boundary', 'rollout')]
        requests = np.asarray([[sample, boundary, a, b] for sample in range(2)
                               for boundary in boundaries for a in range(4) for b in range(4)],
                              dtype=np.int64)
        pool.start(game.action_menu, deadline=deadline)
        evaluator = PreflopContinuations(oracle, tree, seed=seed, repetitions=2,
                                        deadline=deadline, workers=workers,
                                        uncertainty_stride=1, pool=pool)
        values = evaluator.evaluate(roots, requests, nonce=17)
        expected = independent_scalar_payoffs(oracle, tree, roots, requests, seed=seed,
                                               nonce=17, deadline=deadline)
        difference = float(np.max(np.abs(values - expected)))
        if difference > 1e-8:
            raise AssertionError(f"Preflop scalar/parallel payoffs differ by {difference}")
        checks['independent_scalar_parallel_exact_settlements'] = True
        for sample, root in enumerate(roots):
            kwargs = dict(seed=seed, nonce=17, sample=sample, boundary=boundaries[0], repetitions=2)
            primary = rollout_randomness(root._cards, **kwargs)
            audit = rollout_randomness(root._cards, **kwargs, audit=True)
            if primary != audit[:2] or len(audit) != 4:
                raise AssertionError("Audits changed primary payoff streams")
            if primary == rollout_randomness(root._cards, **{**kwargs, 'nonce': 18}):
                raise AssertionError("Updated preflop payoffs reused the same chance streams")
            for deck, _ in audit:
                if len(deck) != 48 or len(set(deck)) != 48 or set(deck).intersection(root._cards):
                    raise AssertionError("Preflop continuation violates exact-card blockers")
        checks['exact_blockers_fresh_updates_and_independent_audits'] = True
        records.append(dict(max_abs_payoff_difference_bb=difference,
                            exact_private_samples=len(roots), payoff_cells=len(requests),
                            diagnostics=evaluator.diagnostics()))
        checks['169_class_hidden_choice_native_thread_parity'] = verify_native_preflop_choices(deadline=deadline)
        evaluator.deadline = time.monotonic() - 1.
        try:
            evaluator.evaluate(roots, requests, nonce=19)
        except SearchBudgetExpired:
            pass
        else:
            raise AssertionError("Expired preflop rollout returned payoffs")
        if evaluator.last_estimates:
            raise AssertionError("Expired preflop batch retained partial estimates")
        checks['expired_batch_returns_no_payoffs'] = True
        checks['workers_stopped'] = pool.close()
        return dict(status='VERIFIED', checks=checks, records=records,
                    elapsed_seconds=time.monotonic() - started,
                    scope='implementation invariants only; not strength or postflop-agent fidelity')
    except Exception as exc:
        return dict(status='FAILED', checks=checks, records=records,
                    error=f'{type(exc).__name__}: {exc}', elapsed_seconds=time.monotonic() - started)
    finally:
        checks['workers_stopped'] = pool.close()
