"""Exact published-root scoring, omitted actions and read-only deadlines."""
import copy
import time

import numpy as np
import pytest

from hunl_escher.adaptive_river_certificate import PublishedRiverCertificate
from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import BlueprintOracle, HANDS
from hunl_escher.parallel_range_search import ParallelRangeSearch
from hunl_escher.range_search import RangeSearchLimit
from hunl_escher.search_cfr import SearchBudgetExpired


class Prior:
    def action_probabilities_from_view(self, view):
        legal = [a for a, flag in enumerate(view.legal_mask) if flag]
        weights = np.asarray([5. if a == 2 else 2. if a == 1 else 1. for a in legal])
        return dict(zip(legal, weights / weights.sum()))


def state(street=3, holes=((48, 49), (0, 1))):
    public = load_hunl_game().new_initial_state()
    for card in (*holes[0], *holes[1]):
        public.apply_native_action(card)
    board = iter((12, 17, 22, 27, 32))
    while len(public._cards) < (9 if street == 3 else 8):
        public.apply_native_action(next(board) if public.is_chance_node() else 1)
    return public


def source_solver(street=3, **kwargs):
    public = state(street)
    reach = np.vstack((np.linspace(.2, 1.2, len(HANDS)), np.linspace(1.3, .3, len(HANDS))))
    return ParallelRangeSearch(public.get_game(), public, reach,
        BlueprintOracle(Prior(), 50000), max_raises=1, threads=2, average_delay=0, **kwargs)


def published(source, weight=.65):
    public = state()
    prior = Prior().action_probabilities_from_view(public.decision_view())
    learned = source.root_policy()
    return {int(i): {action: (1-weight) * probability + weight *
                    (float(learned[i, source.actions.index(action)]) if action in source.actions else 0.)
                    for action, probability in prior.items()}
            for i in np.flatnonzero(source.kernels[source.board].valid)}


def snapshot(source):
    return (source.iterations, copy.deepcopy(source.rng.bit_generator.state),
            {key: (node.regrets.copy(), node.strategy_sum.copy(), node.default.copy())
             for key, node in source.nodes.items()})


def assert_unchanged(source, before):
    assert source.iterations == before[0]
    assert source.rng.bit_generator.state == before[1]
    assert source.nodes.keys() == before[2].keys()
    for key, arrays in before[2].items():
        node = source.nodes[key]
        for actual, expected in zip((node.regrets, node.strategy_sum, node.default), arrays):
            np.testing.assert_array_equal(actual, expected)


def python_value(search, node, player, opponent, profile, *, best=False):
    """Independent Python information-set best response; no native traversal."""
    if node.kind == 'terminal':
        kernel = search.kernels[node.board]
        if node.folder is not None:
            payoff = (-node.spent[player] if node.folder == player else node.spent[1-player]) / 100.
            return payoff * kernel.compatible_mass(opponent)
        return kernel.showdown(opponent, player=player, spent=node.spent)
    assert node.kind == 'decision'
    probabilities = profile[node.context]
    if node.player == player:
        values = np.column_stack([python_value(search, node.children[a], player, opponent,
                                               profile, best=best) for a in node.actions])
        return values.max(axis=1) if best else (values * probabilities).sum(axis=1)
    return sum(python_value(search, node.children[a], player, opponent * probabilities[:, col],
                            profile, best=best) for col, a in enumerate(node.actions))


def python_certificate(certificate, source, rows):
    shadow = certificate.shadow
    profile, root_rows = certificate._profile(source, rows)
    expected_values = python_value(shadow, shadow.root, 0, shadow.reach[1], profile)
    expected = float(shadow.reach[0] @ expected_values / shadow.joint_mass)
    best = [float(shadow.reach[player] @ python_value(shadow, shadow.root, player,
                   shadow.reach[1-player], profile, best=True) / shadow.joint_mass)
            for player in (0, 1)]
    return expected, best, root_rows, profile


def test_full_legal_published_mixture_matches_independent_python_best_responses():
    source = source_solver()
    certificate = None
    try:
        source.advance(5)
        before = snapshot(source)
        rows = published(source)
        certificate = PublishedRiverCertificate(source)
        result = certificate.evaluate(source, rows)
        expected, best, root_rows, profile = python_certificate(certificate, source, rows)
        assert set(certificate.shadow.actions) == set(next(iter(rows.values())))
        assert certificate.extra_root_actions
        assert result['deployed_expected_p0_bb'] == pytest.approx(expected, abs=2e-11)
        np.testing.assert_allclose(result['deployed_best_response_values_bb'], best, atol=2e-11)
        assert result['deployed_nash_conv_bb'] == pytest.approx(sum(best), abs=2e-11)
        for index, row in rows.items():
            np.testing.assert_allclose(root_rows[index], [row[a] for a in certificate.shadow.actions])
        for key, node in certificate.shadow.nodes.items():
            if key != source.root_context and key in source.nodes:
                np.testing.assert_array_equal(profile[key], source._average(source.nodes[key]))
            elif key not in source.nodes:
                np.testing.assert_array_equal(profile[key], node.default)
        assert result['added_root_action_probability'] > 0
        assert certificate.shadow.iterations == 0
        assert not any(n.regrets.any() or n.strategy_sum.any() for n in certificate.shadow.nodes.values())
        assert_unchanged(source, before)
    finally:
        if certificate is not None:
            certificate.close()
        source.close()


def test_pure_omitted_root_action_is_scored_without_projection_or_renormalization():
    source = source_solver()
    certificate = None
    try:
        certificate = PublishedRiverCertificate(source)
        omitted = certificate.extra_root_actions[0]
        assert omitted not in source.actions
        rows = {i: {a: float(a == omitted) for a in row} for i, row in published(source).items()}
        result = certificate.evaluate(source, rows)
        expected, best, _, _ = python_certificate(certificate, source, rows)
        assert result['added_root_action_probability'] == pytest.approx(1.)
        assert result['deployed_expected_p0_bb'] == pytest.approx(expected, abs=2e-11)
        assert result['deployed_nash_conv_bb'] == pytest.approx(sum(best), abs=2e-11)
    finally:
        if certificate is not None:
            certificate.close()
        source.close()


def test_cached_shadow_reads_new_source_averages_without_learning_or_mutating_source():
    source = source_solver()
    certificate = fresh = None
    try:
        certificate = PublishedRiverCertificate(source)
        tree_identity = id(certificate.shadow)
        source.advance(2)
        first = certificate.evaluate(source, published(source))
        source.advance(3)
        before = snapshot(source)
        rows = published(source)
        second = certificate.evaluate(source, rows)
        fresh = PublishedRiverCertificate(source)
        reference = fresh.evaluate(source, rows)
        assert id(certificate.shadow) == tree_identity
        assert first['source_iterations'] == 2 and second['source_iterations'] == 5
        assert second['deployed_nash_conv_bb'] == pytest.approx(reference['deployed_nash_conv_bb'], abs=1e-12)
        assert second['deployed_expected_p0_bb'] == pytest.approx(reference['deployed_expected_p0_bb'], abs=1e-12)
        assert_unchanged(source, before)
    finally:
        for item in (certificate, fresh):
            if item is not None:
                item.close()
        source.close()


def test_expired_certificate_cannot_commit_or_poison_source_or_next_check(monkeypatch):
    source = source_solver()
    certificate = None
    try:
        source.advance(2)
        source.oracle.deadline = time.monotonic() + 600.
        original_oracle_deadline = source.oracle.deadline
        certificate = PublishedRiverCertificate(source, deadline=time.monotonic() + 30.)
        assert source.oracle.deadline == original_oracle_deadline
        before = snapshot(source)
        rows = published(source)
        original = certificate.shadow._compiled_walk
        def abort_second_response(packed, player, *args, **kwargs):
            if player == 1:
                raise SearchBudgetExpired()
            return original(packed, player, *args, **kwargs)
        monkeypatch.setattr(certificate.shadow, '_compiled_walk', abort_second_response)
        assert certificate.evaluate(source, rows, deadline=time.monotonic() + 30.) is None
        assert_unchanged(source, before)
        assert source.oracle.deadline == original_oracle_deadline
        monkeypatch.setattr(certificate.shadow, '_compiled_walk', original)
        assert certificate.evaluate(source, rows, deadline=time.monotonic() + 30.)['status'] == 'complete'
        assert certificate.evaluate(source, rows, deadline=time.monotonic() - 1.) is None
        assert_unchanged(source, before)
    finally:
        if certificate is not None:
            certificate.close()
        source.close()


@pytest.mark.parametrize('defect', ['missing_holding', 'missing_action', 'negative', 'unnormalized', 'nonfinite'])
def test_rejects_partial_or_invalid_published_policy(defect):
    source = source_solver()
    certificate = None
    try:
        certificate = PublishedRiverCertificate(source)
        rows = published(source)
        first = next(iter(rows))
        action = next(iter(rows[first]))
        if defect == 'missing_holding':
            rows.pop(first)
        elif defect == 'missing_action':
            rows[first].pop(action)
        elif defect == 'negative':
            rows[first][action] = -.1
        elif defect == 'unnormalized':
            rows[first][action] += .1
        else:
            rows[first][action] = float('nan')
        with pytest.raises(ValueError):
            certificate.evaluate(source, rows)
    finally:
        if certificate is not None:
            certificate.close()
        source.close()


def test_constructor_deadline_memory_and_street_guards_leave_source_untouched():
    source = source_solver()
    turn = source_solver(street=2)
    try:
        before = snapshot(source)
        old_deadline = source.oracle.deadline
        with pytest.raises(SearchBudgetExpired):
            PublishedRiverCertificate(source, deadline=time.monotonic() - 1.)
        assert source.oracle.deadline == old_deadline
        with pytest.raises(RangeSearchLimit, match='max_memory_bytes'):
            PublishedRiverCertificate(source, max_memory_bytes=1)
        with pytest.raises(ValueError, match='river'):
            PublishedRiverCertificate(turn)
        assert_unchanged(source, before)
    finally:
        source.close()
        turn.close()


def test_closed_certificate_rejects_reuse_and_closes_native_pool():
    source = source_solver()
    certificate = PublishedRiverCertificate(source)
    try:
        certificate.close()
        certificate.close()
        assert certificate.shadow._closed and certificate.shadow._pool is None
        with pytest.raises(RuntimeError, match='closed'):
            certificate.evaluate(source, published(source))
    finally:
        source.close()


def test_shadow_accounts_for_shared_node_tables_and_rejects_tight_remaining_memory():
    source = source_solver()
    certificate = None
    try:
        certificate = PublishedRiverCertificate(source)
        shadow = certificate.shadow
        expected = sum(3 * node.default.nbytes for node in shadow.nodes.values())
        assert shadow._table_bytes == expected
        assert any(key in source.nodes for key in shadow.nodes if key != source.root_context)
        # A source node's prior, regret and average arrays are copied/created,
        # not zero-cost aliases. Force admission below those allocations.
        cap = shadow._fixed_reserve + expected - 1
        with pytest.raises(RangeSearchLimit, match='max_memory_bytes'):
            PublishedRiverCertificate(source, max_memory_bytes=cap)
        assert source._closed is False
    finally:
        if certificate is not None:
            certificate.close()
        source.close()
