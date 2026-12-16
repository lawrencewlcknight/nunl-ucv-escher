"""Resident C++ learning parity, chance streams, cancellation and memory."""
import copy
import gc
import json
import time
import weakref

import numpy as np
import pytest

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import BlueprintOracle, HANDS
from hunl_escher.parallel_range_search import ParallelRangeSearch
from hunl_escher.range_search import RangeSearch, RangeSearchLimit
from hunl_escher.search_cfr import SearchBudgetExpired
from hunl_escher.throughput_range_search import (
    ThroughputRangeSearch, verify_backend, warmup_compiled,
)


class Prior:
    def action_probabilities_from_view(self, view):
        legal = [i for i, flag in enumerate(view.legal_mask) if flag]
        weights = np.asarray([7. if i == 1 else 1. for i in legal])
        return dict(zip(legal, weights / weights.sum()))


def public_state(street=3, holes=((48, 49), (0, 1))):
    state = load_hunl_game().new_initial_state()
    for card in (*holes[0], *holes[1]):
        state.apply_native_action(card)
    board = iter((12, 17, 22, 27, 32))
    while len(state._cards) < (9 if street == 3 else 8):
        state.apply_native_action(next(board)) if state.is_chance_node() else state.apply_action(1)
    return state


def make(cls=ThroughputRangeSearch, *, street=3, state=None, reach=None, **kwargs):
    state = public_state(street) if state is None else state
    if reach is None:
        reach = np.vstack((np.linspace(.2, 1.2, len(HANDS)), np.linspace(1.3, .3, len(HANDS))))
    return cls(state.get_game(), state, reach, BlueprintOracle(Prior(), 50000), **kwargs)


def same_learning(actual, expected, *, tolerance=3e-10):
    assert actual.iterations == expected.iterations
    assert actual.nodes.keys() == expected.nodes.keys()
    assert actual.rng.bit_generator.state == expected.rng.bit_generator.state
    assert actual.board_counts == expected.board_counts
    if hasattr(expected, "sample_draw_counts"):
        assert actual.sample_draw_counts == expected.sample_draw_counts
    for key, node in actual.nodes.items():
        other = expected.nodes[key]
        np.testing.assert_allclose(node.regrets, other.regrets, atol=tolerance, rtol=2e-11)
        np.testing.assert_allclose(node.strategy_sum, other.strategy_sum, atol=tolerance, rtol=2e-11)
        np.testing.assert_array_equal(node.default, other.default)
        assert (node.sweeps, node.average_sweeps) == (other.sweeps, other.average_sweeps)
    np.testing.assert_allclose(actual.root_policy(), expected.root_policy(), atol=tolerance, rtol=2e-11)


@pytest.mark.parametrize("street,raises", [(2, 1), (3, 2)])
@pytest.mark.parametrize("threads", [1, 16])
def test_fixed_round_learning_tables_and_chance_stream_match_control(street, raises, threads):
    kwargs = dict(seed=17, max_raises=raises, average_delay=2, threads=threads)
    control = make(ParallelRangeSearch, street=street, **kwargs)
    candidate = make(street=street, **kwargs)
    try:
        # Separate advance calls exercise continuation, delayed averaging and
        # shared turn tables revisited through different public-card plans.
        for rounds in (1, 2, 4):
            control.advance(rounds)
            candidate.advance(rounds)
            same_learning(candidate, control)
        diagnostics = candidate.diagnostics()
        assert diagnostics["update_rounds"] == diagnostics["root_sweeps"] == 7
        assert 1 <= diagnostics["native_peak_active_workers"] <= threads
        assert diagnostics["native_round_loop"] is True
        assert diagnostics["native_learning_tables"] == len(candidate.nodes)
        assert diagnostics["native_resident_bytes"] > 0
        if street == 2:
            assert diagnostics["public_card_evaluations"] == 7
            assert diagnostics["chance_importance"] == 48 / 44
        else:
            assert diagnostics["public_card_evaluations"] == 0
            for name in ("search_expected_p0_bb", "search_nash_conv_bb", "blueprint_nash_conv_bb"):
                assert candidate.river_certificate()[name] == pytest.approx(control.river_certificate()[name], abs=3e-10)
    finally:
        control.close()
        candidate.close()


@pytest.mark.parametrize("street", [2, 3])
@pytest.mark.parametrize("threads", [1, 16])
def test_long_raise_two_learning_preserves_numpy_multiply_add_order(street, threads):
    # Contracting staged r + t*delta into FMA creates tiny signed-regret
    # differences that grow across regret-matching boundaries. This seed/tree
    # exposed a 0.17 regret difference after 60 rounds before separating those
    # products, despite the six-round smoke test passing normal tolerances.
    kwargs = dict(street=street, seed=17, max_raises=2, average_delay=16, threads=threads)
    control = make(ParallelRangeSearch, **kwargs)
    candidate = make(**kwargs)
    try:
        control.advance(60)
        candidate.advance(60)
        same_learning(candidate, control)
        for key, node in candidate.nodes.items():
            np.testing.assert_array_equal(node.regrets, control.nodes[key].regrets)
            np.testing.assert_array_equal(node.strategy_sum, control.nodes[key].strategy_sum)
    finally:
        control.close()
        candidate.close()


@pytest.mark.parametrize("street", [2, 3])
def test_exact_numpy_reference_including_sparse_ranges_and_own_hand_fallthrough(street):
    # Own reach may be zero for almost every holding. Counterfactual updating
    # must still visit every own hand against the full opponent posterior.
    reach = np.zeros((2, len(HANDS)))
    reach[0, HANDS.index((40, 41))] = 1.
    reach[1, HANDS.index((40, 42))] = .1  # shares a blocker with the own holding
    reach[1, HANDS.index((44, 45))] = .6
    reach[1, HANDS.index((48, 49))] = .3
    kwargs = dict(seed=91, max_raises=1, average_delay=1, reach=reach, street=street)
    reference = make(RangeSearch, **kwargs)
    candidate = make(threads=16, **kwargs)
    try:
        reference.advance(4)
        candidate.advance(4)
        same_learning(candidate, reference, tolerance=2e-9)
        mask = candidate.kernels[candidate.board].valid
        zero_own = mask & (candidate.reach[candidate.root.player] == 0)
        assert np.count_nonzero(candidate.root.regrets[zero_own]) > 0
        for node in candidate.nodes.values():
            invalid = ~candidate.kernels[node.board].valid
            np.testing.assert_array_equal(node.strategy_sum[invalid], 0.)
        # Direct enumeration checks rank/blocker arithmetic used in terminals,
        # independent of both traversal implementations.
        river = candidate.board if street == 3 else next(b for b in candidate.kernels if len(b) == 5)
        kernel = candidate.kernels[river]
        weights = candidate.reach[1]
        values = kernel.showdown(weights, player=0, spent=(900, 1300))
        for hand in ((40, 41), (44, 45), (48, 49)):
            index = HANDS.index(hand)
            if not kernel.valid[index]:
                continue
            expected = 0.
            for other_index, other in enumerate(HANDS):
                if not kernel.valid[other_index] or set(hand) & set(other):
                    continue
                comparison = np.sign(kernel.groups[index] - kernel.groups[other_index])
                payoff = 13. if comparison > 0 else -9. if comparison < 0 else 2.
                expected += weights[other_index] * payoff
            assert values[index] == pytest.approx(expected, abs=1e-12)
    finally:
        candidate.close()


@pytest.mark.parametrize("street", [2, 3])
@pytest.mark.parametrize("abort_after_seat", [0, 1])
def test_aborting_either_native_seat_keeps_last_complete_policy_and_rng(street, abort_after_seat):
    candidate = make(street=street, seed=13, max_raises=1, average_delay=0, threads=16)
    control = make(ParallelRangeSearch, street=street, seed=13, max_raises=1, average_delay=0, threads=16)
    try:
        candidate.advance(2)
        control.advance(2)
        policy = candidate.root_policy().copy()
        rng = copy.deepcopy(candidate.rng.bit_generator.state)
        old = {key: (node.regrets.copy(), node.strategy_sum.copy(), node.sweeps)
               for key, node in candidate.nodes.items()}
        candidate._abort_after_seat = abort_after_seat
        result = candidate.advance(11)
        assert result["stopped_reason"] == "deadline"
        assert result["iterations"] == 2
        assert candidate.rng.bit_generator.state == rng
        np.testing.assert_array_equal(candidate.root_policy(), policy)
        for key, (regrets, averages, sweeps) in old.items():
            np.testing.assert_array_equal(candidate.nodes[key].regrets, regrets)
            np.testing.assert_array_equal(candidate.nodes[key].strategy_sum, averages)
            assert candidate.nodes[key].sweeps == sweeps
        # Any lazily prepared but aborted board remains an unlearned default.
        for key in candidate.nodes.keys() - old.keys():
            node = candidate.nodes[key]
            assert not node.regrets.any() and not node.strategy_sum.any()
        candidate._abort_after_seat = -1
        candidate.advance(3)
        control.advance(3)
        same_learning(candidate, control)
    finally:
        candidate.close()
        control.close()


def test_aborted_buffer_commits_only_complete_prefix_and_restores_exact_draw_stream(monkeypatch):
    candidate = make(street=2, seed=17, max_raises=1, average_delay=0, threads=16)
    control = make(ParallelRangeSearch, street=2, seed=17, max_raises=1, average_delay=0, threads=16)
    try:
        rng = np.random.default_rng(17)
        cards = [int(rng.choice(tuple(candidate.board_counts))) for _ in range(9)]
        for card in set(cards):
            candidate._register(card)
            control._pack(card)
        original = candidate._run_native
        def complete_three_then_expire(buffer):
            status, done, missing = original(buffer[:3])
            assert status == 0 and done == 3
            return 1, done, missing
        monkeypatch.setattr(candidate, "_run_native", complete_three_then_expire)
        result = candidate.advance(9)
        control.advance(3)
        assert result["stopped_reason"] == "deadline" and result["iterations"] == 3
        same_learning(candidate, control)
        monkeypatch.setattr(candidate, "_run_native", original)
        candidate.advance(6)
        control.advance(6)
        same_learning(candidate, control)
    finally:
        candidate.close()
        control.close()


def test_real_native_deadline_and_structural_limit_are_atomic():
    candidate = make(street=2, seed=7, max_raises=1, threads=16)
    try:
        candidate._register(34)
        cards = np.asarray([34], dtype=np.int32)
        out = np.zeros(2, dtype=np.int64)
        status = candidate.native_library.hunl_throughput_run(candidate._handle, cards.ctypes.data,
            1, 0., out.ctypes.data, -1)
        assert status == 1 and out[0] == 0
        assert not any(node.regrets.any() or node.strategy_sum.any() for node in candidate.nodes.values())
        assert candidate.advance(5, deadline=time.monotonic() - 1)["iterations"] == 0
        candidate.deadline = None
        before_rng = copy.deepcopy(candidate.rng.bit_generator.state)
        candidate.max_memory_bytes = candidate._admit(0)
        result = candidate.advance(5)
        assert result["iterations"] == 0 and result["stopped_reason"] == "structural_limit"
        assert candidate.rng.bit_generator.state == before_rng
    finally:
        candidate.close()


def test_shared_turn_information_sets_and_resident_memory_do_not_grow_per_round():
    candidate = make(street=2, seed=11, max_raises=1, threads=16, average_delay=0)
    try:
        # Materialize all cards so a whole buffered sequence can run natively.
        for card in candidate.board_counts:
            candidate._register(card)
        root_id = candidate._native_ids[candidate.root.context]
        assert candidate._native_tables[root_id] is candidate.root
        assert len(candidate._native_tables) == len(candidate.nodes)
        before = candidate.diagnostics()
        addresses = {key: (node.regrets.ctypes.data, node.strategy_sum.ctypes.data)
                     for key, node in candidate.nodes.items()}
        candidate.advance(129)
        after = candidate.diagnostics()
        assert after["native_learning_calls"] - before["native_learning_calls"] == 3
        for key in ("native_resident_bytes", "native_table_allocations", "native_workspace_allocations",
                    "native_cached_plans", "packed_bytes", "table_bytes"):
            assert after[key] == before[key]
        for key, node in candidate.nodes.items():
            assert (node.regrets.ctypes.data, node.strategy_sum.ctypes.data) == addresses[key]
        assert after["public_samples"] == sum(candidate.board_counts.values()) == 129
        assert after["peak_accounted_memory_bytes"] <= after["max_memory_bytes"]
    finally:
        candidate.close()


def test_close_joins_threads_without_invalidating_exported_numpy_views():
    candidate = make(max_raises=1, threads=16, average_delay=0)
    candidate.advance(4)
    expected = candidate.root.regrets.copy()
    exported = np.asarray(candidate.root.regrets)
    owner = weakref.ref(candidate._native_owner)
    candidate.close()
    candidate.close()
    assert candidate._native_owner.closed
    with pytest.raises(RuntimeError, match="closed"):
        candidate.advance(1)
    del candidate
    gc.collect()
    assert owner() is not None
    np.testing.assert_array_equal(exported, expected)
    del exported
    gc.collect()
    assert owner() is None


def test_default_fallback_zero_reach_and_live_private_cards_never_enter_cache():
    shared = {}
    first = make(max_raises=1, threads=1, shared_cache=shared, average_delay=20)
    first.advance(3)
    second = make(max_raises=1, threads=16, shared_cache=shared, average_delay=20,
                  state=public_state(holes=((36, 37), (40, 41))))
    try:
        np.testing.assert_array_equal(first.root_policy(), first.root.default)
        second.advance(3)
        same_learning(second, first)
        assert second.cache_hits > 0
    finally:
        first.close()
        second.close()


@pytest.mark.parametrize("kwargs", [dict(threads=0), dict(threads=17), dict(threads=True),
                                  dict(batch_size=2), dict(batch_size=True)])
def test_backend_rejects_configuration_that_changes_experiment(kwargs):
    with pytest.raises(ValueError):
        make(**kwargs)


def test_memory_admission_and_node_cap_fail_without_learning():
    with pytest.raises(RangeSearchLimit, match="max_memory_bytes"):
        make(max_memory_bytes=1)
    candidate = make(street=2, max_raises=1, threads=1)
    try:
        candidate.max_nodes = candidate.node_count + 1
        rng = copy.deepcopy(candidate.rng.bit_generator.state)
        result = candidate.advance(4)
        assert result["iterations"] == 0 and result["stopped_reason"] == "structural_limit"
        assert candidate.rng.bit_generator.state == rng
    finally:
        candidate.close()


def test_startup_preflight_checks_real_compiled_learning_and_timings():
    warmup = warmup_compiled()
    assert warmup["compiled_backend"] == "cpp17_resident_throughput_full_range"
    assert warmup["native_dependencies"] == ["throughput_kernel.cpp"]
    result = verify_backend()
    assert result["status"] == "VERIFIED"
    assert len(result["checks"]) == 4
    assert result["maximum_absolute_error"] < result["absolute_tolerance"]
    assert {(row["street"], row["threads"]) for row in result["fixed_work_timings"]} == {(2, 1), (2, 16), (3, 1), (3, 16)}
    assert all(row["candidate_native_calls"] == 1 for row in result["fixed_work_timings"])
    json.dumps(result, allow_nan=False)
