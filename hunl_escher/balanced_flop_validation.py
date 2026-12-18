"""Independent finite-game certificate for the public blueprint constraint.

This checks equations and sampling integrity, not poker strength or safety.
The sampled reference reconstructs public choices from returned leaf IDs; it
does not reuse the native RNG, native traversal, or native regret snapshots.
"""
from __future__ import annotations

import numpy as np

from .flop_solver import FlopSolver


def _same(actual, expected, label):
    if not np.allclose(actual, expected, rtol=2e-12, atol=2e-12):
        raise AssertionError(f"Public constraint reference disagrees: {label}")


def verify_terminal_constraint(beta=.5):
    """Closed-form two-round virtual regret and actual behavioral average."""
    nodes = [dict(player=0, actions=[5, 9], children=[1, 2]),
             dict(kind='terminal', value=2.), dict(kind='terminal', value=-1.)]
    prior = np.asarray([.8, .2])
    utility = np.asarray([2., -1.])
    root_weight = 1.7
    with FlopSolver(nodes, {0: prior[None, :]}, buckets=1, threads=1,
                    public_blueprint_floor=beta) as solver:
        solver.prepare(np.zeros((1, 2), dtype=np.int32), [root_weight], seeds=[19])
        if not solver.commit([]):
            raise AssertionError('Constrained terminal batch did not commit')
        first_regret = root_weight * (1 - beta) * (utility - prior @ utility)
        _same(solver.snapshot(0)['regrets'][0], first_regret, 'first virtual regret')
        _same(solver.snapshot(0)['strategy_sum'][0], root_weight * prior, 'first actual average')
        variable = np.asarray([1., 0.])
        actual = beta * prior + (1 - beta) * variable
        solver.prepare(np.zeros((1, 2), dtype=np.int32), [root_weight], seeds=[20])
        if not solver.commit([]):
            raise AssertionError('Second constrained terminal batch did not commit')
        expected = first_regret + root_weight * (1 - beta) * (utility - variable @ utility)
        average = root_weight * (prior + 2 * actual)
        _same(solver.snapshot(0)['regrets'][0], expected, 'second virtual regret')
        _same(solver.snapshot(0)['strategy_sum'][0], average, 'linear actual average')
        _same(solver.strategy(0)[0], average / average.sum(), 'returned actual policy')
        if np.any(solver.strategy(0)[0] < beta * prior - 1e-14):
            raise AssertionError('Averaged behavior violated the blueprint floor')
    return True


def verify_sampled_constraint(beta=.5, rounds=6):
    """Exact multi-round equations with two nested sampled opponent actions.

    Root seat zero has two actions; each leads to TWO seat-one decisions and
    four distinct rollout leaves. Traverser zero requests two sampled leaves;
    traverser one requests four expanded leaves under one sampled root action.
    Nonuniform public proposals, private weights, and both own buckets vary.
    """
    nodes = [dict(player=0, actions=[0, 1], children=[1, 2]),
             dict(player=1, actions=[0, 1], children=[3, 4]),
             dict(player=1, actions=[0, 1], children=[5, 6])]
    nodes += [dict(player=1, actions=[0, 1], children=[7+2*i, 8+2*i]) for i in range(4)]
    nodes += [dict(kind='rollout', boundary=i) for i in range(8)]
    priors = {node: np.asarray([[.2 + .07*node, .8 - .07*node],
                              [.65 - .04*node, .35 + .04*node]]) for node in range(7)}
    proposals = {node: np.asarray([.13 + .03*node, .87 - .03*node]) for node in range(7)}
    pairs = np.asarray([[i % 2, (i // 2) % 2] for i in range(64)], dtype=np.int32)
    weights = np.linspace(.2, 1.8, len(pairs))
    exploration = .65
    fields = ('regrets', 'strategy_sum', 'regret_updates', 'average_updates',
              'regret_weight', 'regret_weight2', 'average_weight', 'average_weight2')
    reference = {node: {name: np.zeros((2, 2) if name in ('regrets', 'strategy_sum') else 2)
                       for name in fields} for node in range(7)}
    with FlopSolver(nodes, priors, buckets=2, threads=1, action_exploration=exploration,
                    public_proposal_priors=proposals, public_blueprint_floor=beta) as serial, \
            FlopSolver(nodes, priors, buckets=2, threads=3, action_exploration=exploration,
                       public_proposal_priors=proposals, public_blueprint_floor=beta) as parallel:
        for iteration in range(1, rounds + 1):
            variable, actual, sampling = {}, {}, {}
            for node in range(7):
                positive = np.maximum(reference[node]['regrets'], 0.)
                mass = positive.sum(axis=1, keepdims=True)
                variable[node] = np.divide(positive, mass, out=priors[node].copy(), where=mass > 0)
                actual[node] = beta * priors[node] + (1 - beta) * variable[node]
                sampling[node] = (1 - exploration) * actual[node] + exploration * proposals[node]
            seeds = np.arange(iteration * 100, iteration * 100 + len(pairs), dtype=np.uint64)
            requests = serial.prepare(pairs, weights, seeds=seeds)
            other = parallel.prepare(pairs, weights, seeds=seeds)
            if not np.array_equal(requests, other):
                raise AssertionError('Constrained traversal depends on thread count')
            payoffs = np.asarray([.23 * boundary + .017 * sample * ((boundary % 3) - 1)
                + .4 * np.sin(iteration + boundary) for sample, boundary, _, _ in requests])

            def update(node, bucket, kind, row, weight):
                reference[node]['regrets' if kind == 'regret' else 'strategy_sum'][bucket] += (
                    weight / len(pairs) * row * (1 if kind == 'regret' else iteration))
                reference[node][kind + '_updates'][bucket] += 1
                reference[node][kind + '_weight'][bucket] += weight
                reference[node][kind + '_weight2'][bucket] += weight * weight

            for sample, (bucket0, bucket1) in enumerate(pairs):
                cells, utility = requests[requests[:, 0] == sample], payoffs[requests[:, 0] == sample]
                if len(cells) != 6:
                    raise AssertionError('Positive constrained target did not produce the complete trace')
                root_values = []
                for action in (0, 1):
                    public_action, middle_action, last_action = int(cells[action, 1]) // 4, \
                        (int(cells[action, 1]) % 4) // 2, int(cells[action, 1]) % 2
                    if public_action != action:
                        raise AssertionError('Root traverser action expansion was reordered')
                    middle, last = 1 + action, 3 + 2 * action + middle_action
                    first_ratio = actual[middle][bucket1, middle_action] / sampling[middle][bucket1, middle_action]
                    last_ratio = actual[last][bucket1, last_action] / sampling[last][bucket1, last_action]
                    root_values.append(first_ratio * last_ratio * utility[action])
                    update(middle, bucket1, 'average', actual[middle][bucket1], weights[sample])
                    update(last, bucket1, 'average', actual[last][bucket1], weights[sample] * first_ratio)
                root_values = np.asarray(root_values)
                update(0, bucket0, 'regret', (1-beta) *
                       (root_values - variable[0][bucket0] @ root_values), weights[sample])
                update(0, bucket0, 'average', actual[0][bucket0], weights[sample])
                public_action = int(cells[2, 1]) // 4
                if not np.array_equal(cells[2:, 1], 4 * public_action + np.arange(4)):
                    raise AssertionError('Seat-one expanded public actions have the wrong leaf trace')
                prefix = actual[0][bucket0, public_action] / sampling[0][bucket0, public_action]
                middle = 1 + public_action
                parent_values = []
                for action in (0, 1):
                    last = 3 + 2 * public_action + action
                    values = -utility[2 + 2*action:4 + 2*action]
                    update(last, bucket1, 'regret', (1-beta) *
                           (values - variable[last][bucket1] @ values), weights[sample] * prefix)
                    # The returned value is actual constrained behavior, NOT
                    # the variable policy used by the regret difference.
                    parent_values.append(actual[last][bucket1] @ values)
                parent_values = np.asarray(parent_values)
                update(middle, bucket1, 'regret', (1-beta) *
                       (parent_values - variable[middle][bucket1] @ parent_values), weights[sample] * prefix)
            if not serial.commit(payoffs) or not parallel.commit(payoffs):
                raise AssertionError('Constrained sampled batch did not commit')
            for node in range(7):
                observed = {**serial.snapshot(node), **serial.support(node)}
                threaded = {**parallel.snapshot(node), **parallel.support(node)}
                for name in fields:
                    _same(observed[name], reference[node][name], f'round {iteration} node {node} {name}')
                    if not np.array_equal(observed[name], threaded[name]):
                        raise AssertionError('Constrained learning depends on native thread count')
                average = reference[node]['strategy_sum']
                mass = average.sum(axis=1, keepdims=True)
                expected_policy = np.divide(average, mass, out=priors[node].copy(), where=mass > 0)
                _same(observed['strategy'], expected_policy, f'round {iteration} returned actual policy')
    return True


def verify_branch_support_recovery():
    nodes = [dict(player=0, actions=[0, 1], children=[1, 2]),
             dict(kind='terminal', value=1.),
             dict(player=1, actions=[0, 1], children=[3, 4]),
             dict(kind='terminal', value=0.), dict(kind='terminal', value=0.)]
    priors = {node: np.asarray([[.5, .5]]) for node in (0, 2)}
    frozen, recovered = [], []
    for beta, records in ((0., frozen), (.5, recovered)):
        with FlopSolver(nodes, priors, buckets=1, threads=1, seed=11,
                        action_exploration=1., public_blueprint_floor=beta) as solver:
            for iteration in range(40):
                solver.prepare(np.zeros((8, 2), dtype=np.int32), np.ones(8))
                solver.commit([])
                if iteration in (0, 39):
                    records.append({**solver.counts(2), **solver.support(2)})
    if not np.array_equal(frozen[0]['regret_updates'], frozen[1]['regret_updates']):
        raise AssertionError('Unconstrained zero-target fixture did not freeze branch updates')
    if not np.array_equal(frozen[0]['regret_ess'], frozen[1]['regret_ess']):
        raise AssertionError('Unconstrained zero-target fixture manufactured branch ESS')
    if not (recovered[1]['regret_updates'][0] > recovered[0]['regret_updates'][0]
            and recovered[1]['regret_updates'][0] >= 16 and recovered[1]['regret_ess'][0] >= 8):
        raise AssertionError('Positive blueprint floor failed to recover genuine branch support')
    return dict(unconstrained_initial_updates=int(frozen[0]['regret_updates'][0]),
                unconstrained_final_updates=int(frozen[1]['regret_updates'][0]),
                constrained_final_updates=int(recovered[1]['regret_updates'][0]),
                constrained_final_ess=float(recovered[1]['regret_ess'][0]))


def verify_hidden_choices_and_zero_floor():
    pairs = np.asarray([[i % 2, (i // 2) % 2] for i in range(32)], dtype=np.int32)
    weights = np.linspace(.2, 2., len(pairs))
    # A sole mandatory public action has no game-theoretic constraint effect;
    # every hidden choice beneath it must remain bit-identical even at beta=.8.
    nodes = [dict(player=0, actions=[1], children=[1]), dict(kind='boundary', boundary=0)]
    with FlopSolver(nodes, {0: np.ones((2, 1))}, buckets=2, threads=1, seed=9,
                    action_exploration=.6) as baseline, \
            FlopSolver(nodes, {0: np.ones((2, 1))}, buckets=2, threads=1, seed=9,
                       action_exploration=.6, public_blueprint_floor=.8) as constrained:
        for _ in range(8):
            first, second = baseline.prepare(pairs, weights), constrained.prepare(pairs, weights)
            if not np.array_equal(first, second):
                raise AssertionError('Public constraint changed hidden choice sampling')
            values = np.asarray([2. * a - b + .3 * (a == b) for _, _, a, b in first])
            baseline.commit(values)
            constrained.commit(values)
            for actor in (0, 1):
                left = {**baseline.continuation_snapshot(0, actor), **baseline.continuation_support(0, actor)}
                right = {**constrained.continuation_snapshot(0, actor), **constrained.continuation_support(0, actor)}
                for key in left:
                    if not np.array_equal(left[key], right[key]):
                        raise AssertionError('Public constraint changed hidden choice learning')
        if not any(np.min(baseline.continuation_snapshot(0, p)['strategy']) < .8/4 for p in (0, 1)):
            raise AssertionError('Hidden-choice fixture did not rule out a uniform floor')
    nodes = [dict(player=0, actions=[0, 1], children=[1, 2]),
             dict(kind='boundary', boundary=0), dict(kind='boundary', boundary=1)]
    prior = {0: np.asarray([[.9, .1], [.2, .8]])}
    with FlopSolver(nodes, prior, buckets=2, threads=1, seed=19,
                    action_exploration=.5) as implicit, \
            FlopSolver(nodes, prior, buckets=2, threads=1, seed=19,
                       action_exploration=.5, public_blueprint_floor=0.) as explicit:
        for _ in range(8):
            first, second = implicit.prepare(pairs, weights), explicit.prepare(pairs, weights)
            if not np.array_equal(first, second):
                raise AssertionError('Explicit zero floor changed request traces')
            values = np.asarray([2. * a - b + .3 * (a == b) + boundary for _, boundary, a, b in first])
            implicit.commit(values)
            explicit.commit(values)
            tables = [(implicit.snapshot(0), explicit.snapshot(0)), (implicit.support(0), explicit.support(0))]
            for boundary in (0, 1):
                for actor in (0, 1):
                    tables += [(implicit.continuation_snapshot(boundary, actor),
                                explicit.continuation_snapshot(boundary, actor)),
                               (implicit.continuation_support(boundary, actor),
                                explicit.continuation_support(boundary, actor))]
            for left, right in tables:
                if not all(np.array_equal(left[key], right[key]) for key in left):
                    raise AssertionError('Explicit zero floor changed learned tables or ESS')
    return True


def verify_public_constraint():
    """Small production preflight certificate; failure is explicit and closed."""
    checks = {}
    try:
        checks['analytic_constrained_terminal_game'] = verify_terminal_constraint()
        checks['sampled_virtual_regret_prefix_and_actual_value_reference'] = verify_sampled_constraint()
        recovery = verify_branch_support_recovery()
        checks['zero_target_branch_support_recovers'] = True
        checks['hidden_choices_unconstrained_and_beta_zero_exact'] = verify_hidden_choices_and_zero_floor()
        return dict(status='VERIFIED', checks=checks, branch_recovery=recovery,
                    scope='fixed public behavioral constraint; not a poker strength or safety certificate')
    except Exception as exc:
        return dict(status='FAILED', checks=checks, error=f'{type(exc).__name__}: {exc}')
