"""Numerical, atomicity and allocation tests exercising the actual C++ engine."""
import copy
import time

import numpy as np
import pytest

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import BlueprintOracle, HANDS
from hunl_escher.parallel_range_search import ParallelRangeSearch, verify_backend, warmup_compiled
from hunl_escher.range_search import RangeSearch, RangeSearchLimit
from hunl_escher.search_cfr import SearchBudgetExpired


class Prior:
    def action_probabilities_from_view(self, view):
        legal = [i for i, flag in enumerate(view.legal_mask) if flag]
        weight = np.asarray([7. if i == 1 else 1. for i in legal])
        return dict(zip(legal, weight / weight.sum()))


def public_state(street=3, holes=((48, 49), (0, 1))):
    s = load_hunl_game().new_initial_state()
    for card in (*holes[0], *holes[1]):
        s.apply_native_action(card)
    board = iter((12, 17, 22, 27, 32))
    while len(s._cards) < (9 if street == 3 else 8):
        s.apply_native_action(next(board)) if s.is_chance_node() else s.apply_action(1)
    return s


def make(cls=ParallelRangeSearch, street=3, state=None, **kwargs):
    state = public_state(street) if state is None else state
    reach = np.vstack((np.linspace(.2, 1.2, len(HANDS)), np.linspace(1.3, .3, len(HANDS))))
    return cls(state.get_game(), state, reach, BlueprintOracle(Prior(), 50000), **kwargs)


@pytest.mark.parametrize("street,raises", [(2, 1), (3, 2)])
@pytest.mark.parametrize("threads", [1, 4])
def test_native_full_range_matches_python_values_and_all_updates(street, raises, threads):
    search = make(street=street, max_raises=raises, threads=threads, batch_size=1)
    try:
        card = 34 if street == 2 else None
        packed = search._pack(card)
        profile = {key: n.default for key, n in search.nodes.items()}
        own = search.kernels[search.board].valid.astype(float)
        for player in (0, 1):
            reference = {}
            expected = search._walk(search.root, player, own, search.reach[1-player],
                                    profile, card, reference)
            actual, pending = search._compiled_walk(packed, player, profile)
            np.testing.assert_allclose(actual, expected, atol=2e-12)
            assert pending.keys() == reference.keys()
            for key in pending:
                for a, b in zip(pending[key], reference[key]):
                    np.testing.assert_allclose(a, b, atol=2e-12)
        diagnostics = search.diagnostics()
        assert 1 <= diagnostics["native_peak_active_workers"] <= threads
        assert diagnostics["native_worker_tasks"] > 0
    finally:
        search.close()


@pytest.mark.parametrize("street", [2, 3])
def test_single_card_native_learning_matches_original_range_search(street):
    kwargs = dict(seed=17, max_raises=1, average_delay=2)
    reference = make(RangeSearch, street=street, **kwargs)
    search = make(street=street, threads=3, batch_size=1, **kwargs)
    try:
        reference.advance(7)
        search.advance(7)
        assert search.iterations == reference.iterations == 7
        assert search.nodes.keys() == reference.nodes.keys()
        for key, node in search.nodes.items():
            np.testing.assert_allclose(node.regrets, reference.nodes[key].regrets, atol=2e-10)
            np.testing.assert_allclose(node.strategy_sum, reference.nodes[key].strategy_sum, atol=2e-10)
            np.testing.assert_allclose(node.default, reference.nodes[key].default, atol=2e-12)
        np.testing.assert_allclose(search.root_policy(), reference.root_policy(), atol=2e-10)
        if street == 3:
            actual, expected = search.river_certificate(), reference.river_certificate()
            for key in ("search_expected_p0_bb", "search_nash_conv_bb", "blueprint_nash_conv_bb"):
                assert actual[key] == pytest.approx(expected[key], abs=2e-10)
    finally:
        search.close()


def test_parallel_batch_matches_independent_serial_frozen_numpy_and_honest_round_counts():
    search = make(street=2, max_raises=1, threads=4, batch_size=4, average_delay=0)
    try:
        cards = [34, 35, 34, 36]
        _, actual = search._batch(cards=cards)
        profile = {key: n.default for key, n in search.nodes.items()}
        own = search.kernels[search.board].valid.astype(float)
        expected = {}
        for card in cards:
            for player in (0, 1):
                pending = {}
                search._walk(search.root, player, own, search.reach[1-player], profile,
                             card, pending)
                for key, arrays in pending.items():
                    if key not in expected:
                        expected[key] = tuple(a.copy() / len(cards) for a in arrays)
                    else:
                        for a, b in zip(expected[key], arrays):
                            a[:] += b / len(cards)
        assert actual.keys() == expected.keys()
        for key in actual:
            for a, b in zip(actual[key], expected[key]):
                np.testing.assert_allclose(a, b, atol=2e-11)
        search._batch = lambda: (cards, actual)
        result = search.advance(1)
        assert result["iterations"] == result["root_sweeps"] == 1
        assert result["public_card_evaluations"] == 4
        assert sum(search.board_counts.values()) == 3
        assert search.board_counts[34] == 1
        assert search.sample_draw_counts[34] == 2
        for key, (delta, average) in actual.items():
            np.testing.assert_allclose(search.nodes[key].regrets, delta, atol=2e-11)
            np.testing.assert_allclose(search.nodes[key].strategy_sum, average, atol=2e-11)
    finally:
        search.close()


def test_expiring_second_seat_does_not_commit_first_seat_or_advance_rng(monkeypatch):
    search = make(max_raises=1, average_delay=0, threads=2)
    original = search._compiled_walk
    before = {k: (n.regrets.copy(), n.strategy_sum.copy()) for k, n in search.nodes.items()}
    rng = copy.deepcopy(search.rng.bit_generator.state)
    def expire(packed, player, *args, **kwargs):
        if player == 1:
            raise SearchBudgetExpired()
        return original(packed, player, *args, **kwargs)
    monkeypatch.setattr(search, "_compiled_walk", expire)
    try:
        assert search.advance(1)["stopped_reason"] == "deadline"
        assert search.iterations == 0 and search.rng.bit_generator.state == rng
        for key, (r, a) in before.items():
            np.testing.assert_array_equal(search.nodes[key].regrets, r)
            np.testing.assert_array_equal(search.nodes[key].strategy_sum, a)
    finally:
        search.close()


def test_native_deadline_interrupts_real_traversal_and_keeps_live_tables():
    search = make(max_raises=2, threads=4)
    try:
        packed = search._pack(None)
        with pytest.raises(SearchBudgetExpired):
            search._compiled_walk(packed, 0, {}, deadline=time.monotonic() - .001)
        assert not any(n.regrets.any() or n.strategy_sum.any() for n in search.nodes.values())
        assert search.advance(1, deadline=time.monotonic() - .001)["iterations"] == 0
        assert search.diagnostics()["stopped_reason"] == "deadline"
    finally:
        search.close()


def test_memory_admission_covers_native_workspace_not_only_persistent_tables():
    with pytest.raises(RangeSearchLimit, match="max_memory_bytes"):
        make(threads=1, max_memory_bytes=1)
    search = make(max_raises=1, threads=2)
    try:
        packed = search._pack(None)
        persistent = search._admit(0)
        assert search._working_bytes(packed) > 0
        search.max_memory_bytes = persistent + search._working_bytes(packed) - 1
        result = search.advance(1)
        assert result["stopped_reason"] == "structural_limit"
        assert result["iterations"] == 0
        assert not any(n.regrets.any() for n in search.nodes.values())
    finally:
        search.close()


def test_cache_reuse_does_not_reuse_regrets_or_observe_live_private_cards():
    shared = {}
    first = make(max_raises=1, threads=1, shared_cache=shared)
    first.advance(3)
    second = make(max_raises=1, threads=1, shared_cache=shared,
                  state=public_state(holes=((36, 37), (40, 41))))
    try:
        assert second.cache_hits > 0
        assert second.iterations == 0
        for key, node in first.nodes.items():
            np.testing.assert_array_equal(node.default, second.nodes[key].default)
            assert not second.nodes[key].regrets.any()
        second.close()
        second.close()
        with pytest.raises(RuntimeError, match="closed"):
            second.advance(1)
    finally:
        first.close()
        second.close()


def test_startup_preflight_executes_real_compiled_checks():
    assert warmup_compiled()["compiled_backend"] == "cpp17_parallel_full_range"
    result = verify_backend()
    assert result["status"] == "VERIFIED"
    assert len(result["checks"]) == 3
    assert result["maximum_absolute_error"] < 1e-11
